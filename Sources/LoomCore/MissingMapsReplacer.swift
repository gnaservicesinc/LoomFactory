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
    public var visitsPerResolution: [String: Int] = [:]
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
        result.visitsPerResolution = training.visitsPerResolution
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
        case imageSize, sourceResolutionLevels, cropsPerHighResImage, visitsPerResolution, epochs, batchSize, gradientAccumulationSteps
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
        visitsPerResolution = try c.decodeIfPresent([String: Int].self, forKey: .visitsPerResolution) ?? [:]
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
        try c.encode(visitsPerResolution, forKey: .visitsPerResolution)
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

    static func visitsPerEpoch(for item: MissingMapsQuadruple, imageSize: Int, highResMultiplier: Int,
                               visitsPerResolution: [String: Int] = [:]) -> Int {
        TrainingSelectionMath.visitsPerEpoch(width: item.width, height: item.height,
                                             imageSize: imageSize, highResMultiplier: highResMultiplier,
                                             visitsPerResolution: visitsPerResolution)
    }

    public static func plan(images: [SourceImage], datasetID: String, settings: MissingMapsSettings,
                            sourceFolder: URL? = nil) -> Self {
        let scoped = images.filter { image in
            guard !image.excludedTrainers.contains(.missingMaps),
                  let cat = image.category?.trimmingCharacters(in: .whitespacesAndNewlines), !cat.isEmpty else {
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
            $0 + visitsPerEpoch(for: $1, imageSize: settings.imageSize, highResMultiplier: settings.cropsPerHighResImage,
                                visitsPerResolution: settings.visitsPerResolution)
        }
        let valVisits = split.validation.reduce(0) {
            $0 + visitsPerEpoch(for: $1, imageSize: settings.imageSize, highResMultiplier: settings.validationCropsPerImage)
        }
        let batches = settings.batchesPerEpoch(pairCount: trainVisits)
        let steps = settings.optimizerStepsPerEpoch(pairCount: trainVisits)
        let resolutionRows = TrainingSelectionMath.resolutionBreakdown(sourceImages: uniqueSources,
            eligible: eligible, training: split.training, validation: split.validation,
            imageSize: settings.imageSize, highResMultiplier: settings.cropsPerHighResImage,
            visitsPerResolution: settings.visitsPerResolution,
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
    public var label: String? = nil
    public var lineage: TrainingLineage? = nil
    public var epochsCompleted: Int? = nil
    public var priorEpochs: Int? = nil
    public var priorUpdates: Int? = nil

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

public struct MissingMapsVersion: Identifiable, Sendable, Equatable {
    public let id: String
    public let directory: URL
    public let datasetID: String
    public let category: String
    public let status: String
    public let createdAt: Date
    public let label: String
    public let notes: String
    public let settings: MissingMapsSettings
    public let requestedSeed: Int?
    public let materialCount: Int
    public let sourceImageCount: Int?
    public let inheritedEpochs: Int
    public let inheritedUpdates: Int
    public let epochsCompleted: Int
    public let updatesCompleted: Int
    public let loss: Double?
    public let validationLoss: Double?
    public let run: MissingMapsRun?
    public let checkpoint: ExperimentalCheckpointRevision?
    public let checkpointVersions: [ExperimentalCheckpointRevision]
    public let history: [ExperimentalEpochMetric]
    public let lineage: TrainingLineage?

    public var totalEpochsCompleted: Int { epochsCompleted + inheritedEpochs }
    public var totalUpdatesCompleted: Int {
        max(run?.updates ?? 0, checkpoint?.totalUpdatesCompleted ?? (updatesCompleted + inheritedUpdates))
    }
    public var canReplace: Bool { run != nil || checkpoint != nil }
    public var canContinueCheckpoint: Bool { checkpoint != nil }
    public var canContinueModel: Bool { run != nil }

    public static func saved(in project: ProjectSnapshot, activeRunID: String? = nil) -> [Self] {
        saved(projectFolder: project.sourceURL.appendingPathComponent(".loom-factory", isDirectory: true),
              projectID: project.projectID, activeRunID: activeRunID)
    }

    static func saved(projectFolder: URL, projectID: String, activeRunID: String? = nil) -> [Self] {
        let folder = ExperimentalRunFiles.root(projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.missingMapsSubdirectory)
        guard FileManager.default.fileExists(atPath: folder.path),
              let entries = try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil) else {
            return []
        }
        let displayMetadata = (try? ExperimentalRunFiles.loadDisplayMetadata(
            projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.missingMapsSubdirectory, projectID: projectID
        )) ?? ExperimentalDisplayMetadata(projectID: projectID)

        return entries.compactMap { entry -> Self? in
            guard (try? ExperimentalRunFiles.ownedRun(entry, projectFolder: projectFolder,
                                                      subdirectory: ExperimentalRunFiles.missingMapsSubdirectory)) != nil,
                  UUID(uuidString: entry.lastPathComponent) != nil else { return nil }
            let runID = entry.lastPathComponent
            let run = try? MissingMapsRun.load(from: entry, projectID: projectID)
            let checkpointVersions = ExperimentalRunFiles.loadCheckpointRevisions(
                in: entry, projectID: projectID,
                expectedProduct: NativeModelProduct.missingMapsReplacer.rawValue,
                expectedArchitecture: NativeArchitecture.missingMapsCompactIdentifier
            )
            let latestCheckpoint = checkpointVersions.first
            let runMeta = ExperimentalRunFiles.loadRunMetadata(
                MissingMapsSettings.self, in: entry, projectID: projectID,
                expectedProduct: NativeModelProduct.missingMapsReplacer.rawValue
            )
            guard run != nil || latestCheckpoint != nil || runMeta != nil else { return nil }

            let latestCheckpointJSON = try? ExperimentalRunFiles.checkpointDescriptor(
                in: entry, projectID: projectID,
                expectedProduct: NativeModelProduct.missingMapsReplacer.rawValue,
                expectedArchitecture: NativeArchitecture.missingMapsCompactIdentifier
            )
            let progressJSON = TrainingRunFiles.optionalJSON(entry.appendingPathComponent("progress.json"))
            let requestJSON = TrainingRunFiles.optionalJSON(entry.appendingPathComponent("request.json"))
            let settingsFile = ExperimentalRunFiles.decodeSettings(
                MissingMapsSettings.self,
                from: (try? Data(contentsOf: entry.appendingPathComponent("settings.json")))
                    .flatMap { try? JSONSerialization.jsonObject(with: $0) }
            )
            guard let resolvedSettings = run?.settings
                ?? ExperimentalRunFiles.decodeSettings(MissingMapsSettings.self, from: latestCheckpointJSON?["settings"])
                ?? runMeta?.settings
                ?? settingsFile else { return nil }

            let datasetID = run?.datasetID ?? latestCheckpointJSON?["dataset_id"] as? String ?? runMeta?.datasetID ?? requestJSON?["dataset_id"] as? String
            let category = run?.category ?? latestCheckpointJSON?["dataset_name"] as? String ?? runMeta?.category ?? requestJSON?["display_name"] as? String
            guard let datasetID, let category else { return nil }
            let validCategory = datasetID.isEmpty ? category == "All categories" : datasetID == ImageMetadataStore.categoryID(category)
            guard validCategory else { return nil }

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
            let valLoss = run?.validationLoss ?? latestCheckpoint?.validationLoss ?? combined.rows.last?.validationLoss

            return MissingMapsVersion(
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
                validationLoss: valLoss,
                run: run,
                checkpoint: latestCheckpoint,
                checkpointVersions: checkpointVersions,
                history: combined.rows,
                lineage: lineage
            )
        }.sorted { $0.createdAt > $1.createdAt }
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

    func slotID(for items: [MissingMapsQuadruple]) -> String {
        let id = items[quadrupleIndex].diffuse.id
        return repeatsPerEpoch > 1 ? "\(id)#\(repeatIndex)" : id
    }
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
    let items: [MissingMapsPreparedBatchItem]
    let offset: Int
    let preparationSeconds: Double

    static func prepare(items: [MissingMapsPreparedBatchItem], quadrupleIndices: [Int], offset: Int, imageSize: Int,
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
            names: names, quadrupleIndices: quadrupleIndices, items: items, offset: offset,
            preparationSeconds: ProcessInfo.processInfo.systemUptime - start)
    }
}

private struct MissingMapsValidationVisit: Sendable {
    let item: MissingMapsQuadruple
    let crop: NativeCropTransform
    let seed: UInt64
}

extension LoomProject {
    public func missingMapsVersions(datasetID: String? = nil) throws -> [MissingMapsVersion] {
        let versions = MissingMapsVersion.saved(projectFolder: projectFolder, projectID: document.id, activeRunID: activeTrainingRunID)
        return datasetID.map { id in versions.filter { $0.datasetID == id } } ?? versions
    }

    public func updateMissingMapsMetadata(runID: String, name: String, notes: String) throws {
        guard !operationActive || activeTrainingControl != nil || modelTestActive else {
            throw LoomError("Finish or stop the current operation before editing a saved missing-maps model.")
        }
        let cleanName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanName.isEmpty else { throw LoomError("Give this missing-maps model or checkpoint a name.") }
        guard try missingMapsVersions().contains(where: { $0.id == runID }) else {
            throw LoomError("Choose a saved missing-maps model belonging to this source project.")
        }
        var metadata = try ExperimentalRunFiles.loadDisplayMetadata(
            projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.missingMapsSubdirectory, projectID: document.id
        )
        metadata.versions.removeAll { $0.runID == runID }
        metadata.versions.append(.init(runID: runID, name: cleanName, notes: notes))
        try ExperimentalRunFiles.saveDisplayMetadata(
            metadata, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.missingMapsSubdirectory
        )
    }

    public func deleteAllMissingMapsRuns() throws -> TrainingRunDeletion {
        try deleteMissingMapsRuns(runIDs: missingMapsVersions().map(\.id))
    }

    public func deleteMissingMapsRuns(runIDs: [String]) throws -> TrainingRunDeletion {
        try deleteMissingMapsRuns(runIDs: runIDs, moveToTrash: { folder in
            var trashed: NSURL?
            try FileManager.default.trashItem(at: folder, resultingItemURL: &trashed)
            return trashed as URL?
        })
    }

    func deleteMissingMapsRuns(runIDs: [String], moveToTrash: @Sendable (URL) throws -> URL?) throws -> TrainingRunDeletion {
        try ExperimentalRunFiles.deleteRuns(
            runIDs: runIDs,
            projectFolder: projectFolder,
            projectID: document.id,
            subdirectory: ExperimentalRunFiles.missingMapsSubdirectory,
            expectedProduct: NativeModelProduct.missingMapsReplacer.rawValue,
            completedFilename: "replacer.json",
            operationActive: operationActive,
            hasActiveTraining: activeTraining != nil,
            processRunning: activeProcess?.isRunning == true,
            moveToTrash: moveToTrash
        )
    }

    @discardableResult
    public func exportMissingMapsCheckpoint(runID: String, checkpointID: String? = nil,
                                            preferBestValidation: Bool = false,
                                            progress: @escaping @Sendable (TrainingEvent) -> Void = { _ in }) async throws -> MissingMapsRun {
        let lease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }
        guard !operationActive else {
            throw LoomError("Finish or stop the current project operation before exporting a saved checkpoint.")
        }
        let original = try ExperimentalRunFiles.runDirectory(
            runID, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.missingMapsSubdirectory
        )
        let descriptor = try ExperimentalRunFiles.checkpointDescriptor(
            in: original, projectID: document.id,
            expectedProduct: NativeModelProduct.missingMapsReplacer.rawValue,
            expectedArchitecture: NativeArchitecture.missingMapsCompactIdentifier,
            checkpointID: checkpointID
        )
        let localUpdates = descriptor["updates"] as? Int ?? 0
        let priorUpdates = descriptor["prior_updates"] as? Int ?? 0
        let totalUpdates = localUpdates + priorUpdates
        guard totalUpdates > 0 else {
            throw LoomError("This checkpoint has no completed training updates to use as a model.")
        }
        guard let settings = ExperimentalRunFiles.decodeSettings(MissingMapsSettings.self, from: descriptor["settings"]),
              let datasetID = descriptor["dataset_id"] as? String,
              let category = descriptor["dataset_name"] as? String else {
            throw LoomError("This checkpoint has incomplete missing-maps model settings.")
        }
        let validCategory = datasetID.isEmpty ? category == "All categories" : datasetID == ImageMetadataStore.categoryID(category)
        guard validCategory else {
            throw LoomError("This checkpoint has an inconsistent category identity.")
        }
        let architecture = try settings.architecture
        let useEMA = settings.useEMA && settings.exportEMAWeights
        let selected = try ExperimentalRunFiles.selectWeights(
            from: original, descriptor: descriptor,
            useEMAWeights: useEMA, preferBestValidation: preferBestValidation
        )
        let cancellation = NativeCancellation()
        operationActive = true
        activeTraining = cancellation
        defer { operationActive = false; activeTraining = nil }

        let parentVersions = try missingMapsVersions(datasetID: datasetID)
        let parentLabel = parentVersions.first(where: { $0.id == runID }).flatMap {
            let clean = $0.label.trimmingCharacters(in: .whitespacesAndNewlines)
            return clean.isEmpty ? $0.category : clean
        } ?? category
        let localEpochs = descriptor["epochs_completed"] as? Int ?? 0
        let priorEpochs = descriptor["prior_epochs"] as? Int ?? 0
        let bestEpoch = descriptor["best_epoch"] as? Int
        let suffix = selected.usedBest && bestEpoch != nil
            ? "best validation epoch \(priorEpochs + bestEpoch!)"
            : "checkpoint epoch \(priorEpochs + localEpochs) · update \(totalUpdates)"
        let exportLabel = "\(parentLabel) · \(suffix)"

        let projectFolderURL = projectFolder
        let projectID = document.id
        let descriptorData = try JSONSerialization.data(withJSONObject: descriptor)
        return try await withTaskCancellationHandler {
            try Task.checkCancellation()
            return try await Task.detached(priority: .userInitiated) {
                try cancellation.check()
                let descriptor = (try? JSONSerialization.jsonObject(with: descriptorData) as? [String: Any]) ?? [:]
                let newID = UUID().uuidString.lowercased()
                let destination = ExperimentalRunFiles.root(
                    projectFolder: projectFolderURL, subdirectory: ExperimentalRunFiles.missingMapsSubdirectory
                ).appendingPathComponent(newID, isDirectory: true)
                let staging = projectFolderURL.appendingPathComponent("checkpoint-exports/" + newID, isDirectory: true)
                try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
                defer { try? FileManager.default.removeItem(at: staging) }

                let weightsURL = staging.appendingPathComponent("weights.safetensors")
                let coreMLURL = staging.appendingPathComponent("replacer.mlmodel")
                try FileManager.default.copyItem(at: selected.url, to: weightsURL)
                guard try NativeFileHash.sha256(weightsURL) == selected.sha256 else {
                    throw LoomError("The selected checkpoint weights changed before export.")
                }
                let tensors = try NativeWeights.read(from: weightsURL)
                progress(.init(type: "status", message: "Exporting missing-maps checkpoint as a model…"))
                let compiled = try NativeCoreML.export(
                    weights: tensors, architecture: architecture,
                    imageSize: max(1024, settings.imageSize), to: coreMLURL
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
                    projectID: projectID, runID: newID, product: architecture.mapKind,
                    datasetID: datasetID, category: category, label: exportLabel,
                    createdAt: createdAt, settings: settings, requestedSeed: requestedSeed,
                    lineage: lineage, status: "completed"
                )
                try ExperimentalRunFiles.writeRunMetadata(runMetadata, to: staging)

                let history = descriptor["history"] as? [[String: Any]] ?? []
                let exportedRow = selected.usedBest && bestEpoch != nil
                    ? history.first(where: { $0["epoch"] as? Int == bestEpoch }) : history.last
                let loss = (exportedRow?["loss"] as? Double) ?? (descriptor["latest_loss"] as? Double) ?? 0
                let valLoss = (exportedRow?["validation_loss"] as? Double) ?? (descriptor["best_validation_loss"] as? Double) ?? (descriptor["latest_validation_loss"] as? Double)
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
                    "schema": "loom-factory-missing-maps-checkpoint-export-v1",
                    "project_id": projectID,
                    "product": architecture.mapKind,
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

                let run = MissingMapsRun(
                    id: newID, projectID: projectID, datasetID: datasetID, category: category,
                    settings: settings, createdAt: createdAt, materialCount: materialCount,
                    sourceImageCount: sourceImageCount, updates: totalUpdates, loss: loss,
                    validationLoss: valLoss, weightsSHA256: weightsSHA, coreMLSHA256: coreMLSHA,
                    architecture: architecture.identifier, product: architecture.mapKind,
                    requestedSeed: requestedSeed, label: exportLabel, lineage: lineage,
                    epochsCompleted: selected.usedBest && bestEpoch != nil ? bestEpoch : localEpochs,
                    priorEpochs: priorEpochs, priorUpdates: priorUpdates
                )
                try encoder.encode(run).write(to: staging.appendingPathComponent("replacer.json"), options: .atomic)
                try cancellation.check()
                try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
                try FileManager.default.moveItem(at: staging, to: destination)
                progress(.init(type: "completed", message: "Checkpoint saved as a standalone missing-maps model", progress: 1))
                return run
            }.value
        } onCancel: { cancellation.cancel() }
    }

    public func trainMissingMapsReplacer(datasetID: String, settings requested: MissingMapsSettings,
                                         start: TrainingStart = .fresh, runLabel: String = "",
                                         auditOnStart: Bool = false,
                                         progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> MissingMapsRun {
        guard !operationActive else { throw LoomError("Finish the current operation before training a missing-maps model.") }
        let lease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }

        let runID = UUID().uuidString.lowercased()
        let folder = projectFolder.appendingPathComponent("missing-map-replacers/" + runID, isDirectory: true)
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
        if !datasetID.isEmpty, initialSnapshot.closedCategories.contains(where: { $0.id == datasetID }) {
            throw LoomError("Reopen this category from Models before training a missing-maps model.")
        }

        var resolved = requested
        let requestedSeed = requested.seed
        var preparedWeights: [String: NativeTensor]? = nil
        var preparedOptimizerState: [String: NativeTensor]? = nil
        var preparedEMAWeights: [String: NativeTensor]? = nil
        var preparedUpdateCount = 0
        var preparedLineage: TrainingLineage? = nil
        var sourceDescriptor: [String: Any]? = nil
        var sourceKind: TrainingWeightSource? = nil
        var sourceRunID: String? = nil
        var sourceDescriptorSettings: [String: Any]? = nil
        var sourceCheckpointDescriptor: [String: Any]? = nil
        var sourceCheckpointFolder: URL? = nil

        switch start {
        case .fresh:
            break
        case .model(let parentID):
            let parentFolder = try ExperimentalRunFiles.runDirectory(
                parentID, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.missingMapsSubdirectory
            )
            let parentRun = try MissingMapsRun.load(from: parentFolder, projectID: document.id)
            guard parentRun.datasetID == datasetID else {
                throw LoomError("The selected missing-maps model belongs to a different category.")
            }
            let file = parentFolder.appendingPathComponent("weights.safetensors")
            try ManagedArtifactFiles.regularUnlinked(file)
            let hash = try NativeFileHash.sha256(file)
            guard hash == parentRun.weightsSHA256 else {
                throw LoomError("The selected missing-maps model weights checksum changed.")
            }
            resolved.width = parentRun.settings.width
            preparedWeights = try NativeWeights.read(from: file)
            preparedLineage = TrainingLineage(parentRunID: parentID, source: .model, weightsSHA256: hash)
            sourceKind = .model
            sourceRunID = parentID
            let parentProgress = TrainingRunFiles.optionalJSON(parentFolder.appendingPathComponent("progress.json"))
            var trainingDict: [String: Any] = [
                "epochs": parentProgress?["epochs_completed"] as? Int ?? parentRun.epochsCompleted ?? parentRun.settings.epochs,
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
                parentID, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.missingMapsSubdirectory
            )
            let descriptor = try ExperimentalRunFiles.checkpointDescriptor(
                in: parentFolder, projectID: document.id,
                expectedProduct: NativeModelProduct.missingMapsReplacer.rawValue,
                expectedArchitecture: NativeArchitecture.missingMapsCompactIdentifier
            )
            guard descriptor["dataset_id"] as? String == datasetID,
                  let savedSettings = ExperimentalRunFiles.decodeSettings(MissingMapsSettings.self, from: descriptor["settings"]) else {
                throw LoomError("The selected checkpoint does not match this missing-maps category.")
            }
            guard let weightsPath = descriptor["weights_path"] as? String,
                  let weightsSHA = descriptor["weights_sha256"] as? String else {
                throw LoomError("The selected checkpoint is missing its saved weights checksum.")
            }
            let weightsFile = try TrainingRunFiles.containedFile(weightsPath, directory: parentFolder)
            let actualHash = try NativeFileHash.sha256(weightsFile)
            guard actualHash == weightsSHA else {
                throw LoomError("The saved checkpoint weights checksum changed. Choose another version.")
            }
            resolved.width = savedSettings.width
            preparedWeights = try NativeWeights.read(from: weightsFile)
            preparedLineage = TrainingLineage(parentRunID: parentID, source: .checkpoint, weightsSHA256: actualHash)
            sourceKind = .checkpoint
            sourceRunID = parentID
            sourceDescriptor = descriptor
            sourceDescriptorSettings = descriptor["settings"] as? [String: Any]
            sourceCheckpointDescriptor = descriptor
            sourceCheckpointFolder = parentFolder

            if requestedSeed != -1,
               let savedJSON = sourceDescriptorSettings,
               let optPath = descriptor["optimizer_path"] as? String,
               let optSHA = descriptor["optimizer_sha256"] as? String {
                let optimizerKeys = [
                    "mode", "optimizer", "weightDecay", "excludeNormAndBiasFromWeightDecay",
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
                    preparedOptimizerState = try NativeWeights.read(from: optFile)
                    preparedUpdateCount = count
                    if tempSettings.useEMA,
                       let emaPath = descriptor["ema_weights_path"] as? String,
                       let emaSHA = descriptor["ema_weights_sha256"] as? String {
                        let emaFile = try TrainingRunFiles.containedFile(emaPath, directory: parentFolder)
                        guard try NativeFileHash.sha256(emaFile) == emaSHA else {
                            throw LoomError("The saved EMA weights checksum is invalid. Choose another saved version.")
                        }
                        preparedEMAWeights = try NativeWeights.read(from: emaFile)
                    }
                }
            }
        }

        if resolved.seed == -1 { resolved.seed = Int.random(in: 0...Int(Int32.max)) }
        let settings = resolved
        let architecture = try settings.architecture
        let settingsDict = try ExperimentalRunFiles.encodeDictionary(settings)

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
        let validationIDs = Set(validationItems.map(\.diffuse.id))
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
                                                         highResMultiplier: settings.cropsPerHighResImage,
                                                         visitsPerResolution: settings.visitsPerResolution)
            return (0..<repeats).map { MissingMapsVisit(quadrupleIndex: idx, repeatIndex: $0, repeatsPerEpoch: repeats) }
        }
        guard !epochTemplate.isEmpty else {
            throw LoomError("At least one training resolution must have 1 or more visits per epoch.")
        }
        let validationVisits: [MissingMapsValidationVisit] = validationItems.flatMap { item in
            factoryValidationCrops(width: item.width, height: item.height,
                size: settings.imageSize, count: settings.validationCropsPerImage).map { crop in
                MissingMapsValidationVisit(item: item, crop: crop,
                    seed: MissingMapsFlow.deterministicValidationSeed(validationSeed: settings.validationSeed,
                                                                        item: item, crop: crop, mode: settings.mode))
            }
        }
        let proofEntries: [(label: String, urls: [URL])] = source.map { item in
            let isVal = validationIDs.contains(item.diffuse.id)
            return (label: "\(item.diffuse.id)|\(item.width)x\(item.height)|\(isVal)",
                    urls: [item.diffuse.url, item.normal.url, item.roughness.url, item.depth.url])
        }
        let proofs = try NativeSourceProofStore(
            urls: source.flatMap { [$0.diffuse.url, $0.normal.url, $0.roughness.url, $0.depth.url] },
            cancellation: token
        )

        var restoredCursor: ExperimentalCheckpointCursor? = nil
        var restoredDescriptor: [String: Any]? = nil
        var restoredBestWeights: [String: NativeTensor]? = nil
        if preparedOptimizerState != nil,
           let descriptor = sourceCheckpointDescriptor,
           let parentFolder = sourceCheckpointFolder,
           descriptor["status"] as? String != "completed",
           let savedJSON = sourceDescriptorSettings,
           ExperimentalRunFiles.settingsCompatible(savedJSON, current: settingsDict),
           let cursorObj = descriptor["resume_cursor"] {
            let cursor = try JSONDecoder().decode(
                ExperimentalCheckpointCursor.self,
                from: JSONSerialization.data(withJSONObject: cursorObj)
            )
            let expectedFingerprint = try proofs.fingerprint(entries: proofEntries, cancellation: token)
            guard cursor.sourceFingerprint == expectedFingerprint else {
                throw LoomError("The 4-map material sources changed since this checkpoint. Continue exported model weights or start with random seed −1.")
            }
            let effectiveBatch = settings.effectiveBatchSize
            let stepsPerEpoch = plan.optimizerStepsPerEpoch
            let validSlots = Set(epochTemplate.map { $0.slotID(for: trainingItems) })
            guard cursor.epoch >= 0, cursor.epoch <= settings.epochs,
                  cursor.order.isEmpty || cursor.epoch < settings.epochs,
                  cursor.nextWindow >= 0, cursor.nextWindow <= epochTemplate.count,
                  (cursor.order.isEmpty && cursor.nextWindow == 0)
                    || (cursor.order.count == epochTemplate.count && Set(cursor.order) == validSlots),
                  cursor.crops.count == cursor.order.count,
                  cursor.sampleSeeds.count == cursor.order.count,
                  cursor.processedCount == cursor.nextWindow,
                  cursor.nextWindow == epochTemplate.count || cursor.nextWindow % effectiveBatch == 0,
                  let completed = descriptor["updates"] as? Int, completed > 0,
                  let rows = descriptor["history"] as? [[String: Any]], rows.count == cursor.epoch,
                  cursor.epochUpdates == (cursor.nextWindow + effectiveBatch - 1) / effectiveBatch,
                  completed == cursor.epoch * stepsPerEpoch + cursor.epochUpdates else {
                throw LoomError("This checkpoint's epoch position is incompatible with the requested training run. Use at least \(cursor.epoch + 1) epochs or continue exported model weights.")
            }
            restoredCursor = cursor
            restoredDescriptor = descriptor
            if let bestPath = descriptor["best_weights_path"] as? String {
                let bestFile = try TrainingRunFiles.containedFile(bestPath, directory: parentFolder)
                guard descriptor["best_weights_sha256"] as? String == (try NativeFileHash.sha256(bestFile)) else {
                    throw LoomError("The saved best-validation weights checksum changed.")
                }
                restoredBestWeights = try NativeWeights.read(from: bestFile)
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
        let bestWeightsURL = folder.appendingPathComponent("best.safetensors")
        let coreML = folder.appendingPathComponent("replacer.mlmodel")

        var runMetadata = ExperimentalRunMetadataFile(
            projectID: document.id, runID: runID, product: architecture.mapKind,
            datasetID: datasetID, category: categoryName, label: cleanLabel,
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
            "schema": "loom-factory-missing-maps-v1",
            "project_id": document.id,
            "product": architecture.mapKind,
            "architecture": architecture.identifier,
            "dataset_id": datasetID,
            "display_name": categoryName,
            "material_count": plan.materialCount,
            "source_image_count": plan.sourceSetCount,
            "training_set_count": plan.trainingCount,
            "validation_set_count": plan.validationCount,
            "requested_seed": requestedSeed,
            "settings": settingsDict,
            "samples": source.map { [
                "id": $0.diffuse.id,
                "diffuse": $0.diffuse.url.path,
                "normal": $0.normal.url.path,
                "roughness": $0.roughness.url.path,
                "depth": $0.depth.url.path,
                "split": validationIDs.contains($0.diffuse.id) ? "validation" : "training"
            ] }
        ]
        requestJSON.merge(versionJSON) { _, new in new }
        try ExperimentalRunFiles.writeJSON(requestJSON, to: folder.appendingPathComponent("request.json"))

        let projectID = document.id
        let immutableStamps = stamps
        let immutableProofs = proofs
        let immutableInitialWeights = preparedWeights
        let immutableOptimizerState = preparedOptimizerState
        let immutableEMAWeights = preparedEMAWeights
        let immutableInitialUpdateCount = preparedUpdateCount
        let immutableCursor = restoredCursor
        let restoredUpdatesCount = restoredDescriptor?["updates"] as? Int ?? 0
        let restoredEpochElapsedSeconds = restoredDescriptor?["epoch_elapsed_seconds"] as? Double ?? 0
        let restoredHistoryData = try JSONSerialization.data(withJSONObject: restoredDescriptor?["history"] as? [[String: Any]] ?? [])
        let immutableBestWeights = restoredBestWeights
        let immutableInherited = try SendableContinuationSnapshot(inherited)
        let settingsDictData = try JSONSerialization.data(withJSONObject: settingsDict)
        let versionJSONData = try JSONSerialization.data(withJSONObject: versionJSON)

        let result: (Int, Double, Double?, Int)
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
                        seed: UInt64(settings.seed), weights: immutableInitialWeights,
                        optimizerState: immutableOptimizerState, initialUpdateCount: immutableInitialUpdateCount,
                        device: settings.device.rawValue, cancellation: token, emaWeights: immutableEMAWeights)
                    let cache = NativeImageCache(policy: settings.cacheImagesInMemory
                        ? .bounded(byteLimit: settings.imageCacheLimitMB * 1024 * 1024) : .stream)
                    let cropBytesPerBatch = max(1, settings.batchSize * settings.imageSize * settings.imageSize * 80)
                    let prepDepth = min(16, max(2, (256 * 1024 * 1024) / cropBytesPerBatch))
                    let preparation = NativePreparationPipeline<MissingMapsPreparedBatch>(cancellation: token, capacity: prepDepth)
                    defer { preparation.close(); cache.clear(); NativeImages.clearDecodedPixelCache() }

                    let stepsPerEpoch = plan.optimizerStepsPerEpoch
                    let total = plan.totalOptimizerUpdates
                    let paramCount = settings.parameterCount()
                    let effectiveBatch = settings.effectiveBatchSize
                    let useEMAWeights = settings.useEMA && settings.exportEMAWeights

                    var tracker = TrainingProgressTracker(totalEpochs: settings.epochs,
                        trainingImages: epochTemplate.count, validationImages: validationVisits.count,
                        stepsPerEpoch: stepsPerEpoch, checkpointEveryEpochs: settings.checkpointEveryEpochs,
                        startSeconds: clock())

                    var update = immutableCursor != nil ? restoredUpdatesCount : 0
                    var history: [[String: Any]] = immutableCursor != nil ? restoredLocalHistory : []
                    var lastLoss = (history.last?["loss"] as? Double) ?? 0.0
                    var lastValidationLoss = history.last?["validation_loss"] as? Double
                    var bestLoss = immutableCursor?.bestLoss
                    var bestEpoch = immutableCursor?.bestEpoch
                    var staleEpochs = immutableCursor?.staleEpochs ?? 0
                    var stoppedEarly = immutableCursor?.stoppedEarly ?? false
                    var bestWeights = immutableBestWeights
                    var augmentation = immutableCursor?.augmentation ?? NativeAugmentationPlan(
                        seed: settings.seed, cropRefresh: "per_epoch",
                        augmentationRefresh: settings.augmentationRefresh.rawValue
                    )
                    if immutableCursor == nil && immutableInherited.epochs > 0 {
                        augmentation.setContinuationEpochOffset(immutableInherited.epochs)
                    }
                    var random = FactoryRandom(seed: UInt64(settings.seed))
                    if immutableCursor == nil && immutableInherited.epochs > 0 {
                        random.state ^= UInt64(immutableInherited.epochs) &* 0x9e3779b97f4a7c15
                        _ = random.next()
                    }
                    if let savedState = immutableCursor?.randomState { random.state = savedState }
                    var cursor = immutableCursor
                    var fingerprint = immutableCursor?.sourceFingerprint

                    tracker.restore(
                        epoch: immutableCursor.map { $0.epoch + ($0.order.isEmpty ? 0 : 1) } ?? 0,
                        stepInEpoch: immutableCursor?.epochUpdates ?? 0,
                        completedSteps: update,
                        completedImages: (immutableCursor?.epoch ?? 0) * epochTemplate.count + (immutableCursor?.processedCount ?? 0),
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
                                epoch: event.epoch.map { $0 + priorEpochs }, loss: event.loss, validationLoss: event.validationLoss,
                                learningRate: event.learningRate, stepLoss: event.stepLoss ?? snap.stepLoss,
                                rollingLoss: event.rollingLoss ?? snap.rollingLoss,
                                update: event.update.map { $0 + priorUpdates },
                                totalUpdates: event.totalUpdates.map { $0 + priorUpdates },
                                parameterCount: event.parameterCount ?? paramCount,
                                effectiveBatchSize: event.effectiveBatchSize ?? effectiveBatch,
                                gradientNorm: event.gradientNorm, gradientClipThreshold: event.gradientClipThreshold,
                                trainingProgress: snap, cycleTiming: event.cycleTiming)
                            progress(merged)

                            var row: [String: Any] = ["event": merged.type, "message": merged.message, "backend": "swift-mpsgraph-metal"]
                            if let v = merged.progress { row["progress"] = v }
                            if let v = merged.epoch { row["epoch"] = v }
                            if let v = merged.loss { row["loss"] = v }
                            if let v = merged.validationLoss { row["validation_loss"] = v }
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
                                   validationLoss: previous["validation_loss"] as? Double,
                                   learningRate: previous["learning_rate"] as? Double,
                                   update: previous["update"] as? Int,
                                   gradientNorm: previous["mean_gradient_norm"] as? Double,
                                   gradientClipThreshold: previous["gradient_clip_threshold"] as? Double),
                             inheritedOffsets: false)
                    }

                    emit(.init(type: "start",
                        message: "\(categoryName) · \(plan.trainingMaterialCount) materials · \(plan.trainingCount) aligned 4-map sets · \(epochTemplate.count) crops/epoch · \(stepsPerEpoch) updates/epoch · seed \(settings.seed)",
                        progress: total > 0 ? Double(update) / Double(total) : 0,
                        update: update, totalUpdates: total,
                        parameterCount: paramCount, effectiveBatchSize: effectiveBatch))

                    func verifyItem(_ item: MissingMapsQuadruple) throws {
                        for (image, role) in [(item.diffuse, MapRole.diffuse), (item.normal, .normal),
                                              (item.roughness, .roughness), (item.depth, .depth)] {
                            guard let current = FileStamp.stat(image.url.path),
                                  let expected = immutableStamps[image.url], current.sameContent(as: expected),
                                  let tag = try ImageMetadataStore.read(image.url), tag.id == image.id,
                                  tag.pairingKey == item.pairingKey, tag.ignored != true, tag.role == role,
                                  !(tag.excludedTrainers ?? []).contains(.missingMaps),
                                  tag.category.map(ImageMetadataStore.categoryID) == item.categoryID else {
                                throw LoomError("A training image or tag changed. Refresh and train again.")
                            }
                            try immutableProofs.check(image.url)
                        }
                    }
                    func selectedWeights() throws -> [String: NativeTensor] {
                        if useEMAWeights, let ema = try session.emaWeights() { return ema }
                        return try session.weights()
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
                    func checkpoint(_ status: String, epochComplete: Bool = true) throws {
                        guard update > 0 else { return }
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
                                       update: update, totalUpdates: total))
                            var descriptor: [String: Any] = [
                                "schema": "loom-factory-checkpoint-v1",
                                "status": status,
                                "project_id": projectID,
                                "dataset_id": datasetID,
                                "dataset_name": categoryName,
                                "kind": "experimental",
                                "product": architecture.mapKind,
                                "architecture": architecture.identifier,
                                "architecture_config": architecture.descriptor,
                                "settings": settingsDict,
                                "requested_seed": requestedSeed,
                                "material_count": plan.materialCount,
                                "source_image_count": plan.sourceSetCount,
                                "epochs_completed": history.count,
                                "updates": update,
                                "history": history,
                                "optimizer_updates": session.updateCount,
                                "backend": "swift-mpsgraph-metal",
                                "saved_at": timestampFormatter.string(from: Date())
                            ]
                            if lastLoss > 0 || !history.isEmpty {
                                descriptor["latest_loss"] = history.last?["loss"] as? Double ?? lastLoss
                            }
                            if let latestVal = history.last?["validation_loss"] as? Double ?? lastValidationLoss {
                                descriptor["latest_validation_loss"] = latestVal
                            }
                            if let bestEpoch, let bestLoss {
                                descriptor["best_epoch"] = bestEpoch
                                descriptor["best_validation_loss"] = bestLoss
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
                                bestWeights: bestWeights,
                                emaWeights: try session.emaWeights(),
                                descriptor: descriptor,
                                directory: folder
                            )
                            tracker.checkpointCompleted(durationSeconds: clock() - ckptStart, epochComplete: epochComplete, now: clock())
                            emit(.init(type: "checkpoint",
                                       message: "Checkpoint saved at total update \(immutableInherited.updates + update)",
                                       epoch: history.count, update: update, totalUpdates: total))
                        }
                    }
                    func automaticCheckpoint(_ status: String, epochComplete: Bool = true) {
                        do { try checkpoint(status, epochComplete: epochComplete) }
                        catch {
                            emit(.init(type: "warning",
                                       message: "Automatic checkpoint failed; training continues. \(error.localizedDescription)",
                                       update: update, totalUpdates: total))
                        }
                    }
                    func serviceCheckpointRequest() throws {
                        guard update > 0 else { return }
                        guard let stop = control.beginRequest() else {
                            control.servicePendingTest()
                            return
                        }
                        emit(.init(type: "checkpoint_saving",
                                   message: stop ? "Saving latest checkpoint before stopping…" : "Saving requested checkpoint…",
                                   update: update, totalUpdates: total))
                        do {
                            try checkpoint(stop ? "saved_stopped" : "training", epochComplete: false)
                            if stop { try writeProgress("saved_stopped") }
                        } catch {
                            control.complete(.failure(error))
                            emit(.init(type: "checkpoint_failed",
                                       message: "Checkpoint was not saved; training continues. \(error.localizedDescription)",
                                       update: update, totalUpdates: total))
                            return
                        }
                        control.complete(.success(.init(runDirectory: folder, completedUpdates: update + immutableInherited.updates, stopped: stop)))
                        emit(.init(type: "checkpoint_saved",
                                   message: "Checkpoint saved at total update \(immutableInherited.updates + update)\(stop ? "; stopping training" : "; training continues")",
                                   update: update, totalUpdates: total))
                        if stop {
                            token.cancel()
                            throw TrainingSavedStop(runID: runID)
                        }
                    }

                    do {
                        let startEpoch = stoppedEarly ? settings.epochs : (immutableCursor?.epoch ?? 0)
                        for epoch in startEpoch..<settings.epochs {
                            try token.check()
                            tracker.beginEpoch(epoch: epoch + 1, now: clock())
                            let restoring = cursor?.epoch == epoch && cursor?.order.isEmpty == false ? cursor : nil
                            if let restoring {
                                tracker.restoreEpochPosition(
                                    stepInEpoch: restoring.epochUpdates,
                                    imageIndex: restoring.processedCount,
                                    elapsedSeconds: restoredEpochElapsedSeconds
                                )
                            }
                            var order = epochTemplate
                            if let restoring {
                                let visitsBySlot = Dictionary(uniqueKeysWithValues: order.map { ($0.slotID(for: trainingItems), $0) })
                                order = restoring.order.compactMap { visitsBySlot[$0] }
                                guard order.count == epochTemplate.count else {
                                    throw LoomError("Missing-maps sources no longer match the saved checkpoint order.")
                                }
                            } else if settings.shuffleEachEpoch {
                                order.shuffle(using: &random)
                            }
                            let firstWindow = restoring?.nextWindow ?? 0
                            var epochCrops = restoring?.crops ?? []
                            var epochSampleSeeds = restoring?.sampleSeeds ?? []
                            var pendingBatches: [([MissingMapsPreparedBatchItem], [Int], Int)] = []

                            for window in stride(from: firstWindow, to: order.count, by: effectiveBatch) {
                                let end = min(window + effectiveBatch, order.count)
                                for offset in stride(from: window, to: end, by: settings.batchSize) {
                                    let sliceEnd = min(offset + settings.batchSize, end)
                                    let slice = Array(order[offset..<sliceEnd])
                                    let items: [MissingMapsPreparedBatchItem]
                                    if restoring != nil {
                                        items = slice.enumerated().map { idx, visit in
                                            let globalIdx = offset + idx
                                            return MissingMapsPreparedBatchItem(
                                                item: trainingItems[visit.quadrupleIndex],
                                                crop: epochCrops[globalIdx],
                                                seed: epochSampleSeeds[globalIdx]
                                            )
                                        }
                                    } else {
                                        items = try slice.map { visit in
                                            let item = trainingItems[visit.quadrupleIndex]
                                            let crop = try augmentation.transform(
                                                sampleID: item.diffuse.id, epoch: epoch,
                                                width: item.width, height: item.height, size: settings.imageSize,
                                                flip: settings.flipCrops, rotate: false,
                                                repeatIndex: visit.repeatIndex, repeatsPerEpoch: visit.repeatsPerEpoch
                                            )
                                            let itemSeed = random.next()
                                            epochCrops.append(crop)
                                            epochSampleSeeds.append(itemSeed)
                                            return MissingMapsPreparedBatchItem(item: item, crop: crop, seed: itemSeed)
                                        }
                                    }
                                    pendingBatches.append((items, slice.map(\.quadrupleIndex), offset))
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
                                step: firstWindow >= order.count && update > 0 ? max(0, update - 1) : update,
                                totalSteps: total, stepsPerEpoch: stepsPerEpoch,
                                warmupEpochs: settings.warmupEpochs, schedule: settings.learningRateSchedule.rawValue,
                                minimumRatio: settings.minimumLearningRateRatio, warmupUpdates: settings.warmupUpdates
                            )

                            func updateCursor(nextWindow: Int) {
                                cursor = ExperimentalCheckpointCursor(
                                    epoch: epoch,
                                    nextWindow: nextWindow,
                                    order: order.map { $0.slotID(for: trainingItems) },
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
                                    bestLoss: bestLoss,
                                    bestEpoch: bestEpoch,
                                    staleEpochs: staleEpochs,
                                    stoppedEarly: stoppedEarly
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
                                let imageSize = settings.imageSize, mode = settings.mode
                                try preparation.submit { workerCancel in
                                    for entry in items {
                                        for url in [entry.item.diffuse.url, entry.item.normal.url,
                                                    entry.item.roughness.url, entry.item.depth.url] {
                                            try immutableProofs.ensure(url, cancellation: workerCancel)
                                        }
                                    }
                                    return try MissingMapsPreparedBatch.prepare(
                                        items: items, quadrupleIndices: indices, offset: offset,
                                        imageSize: imageSize, mode: mode, cache: cache, cancellation: workerCancel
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
                                    step: update, totalSteps: total, stepsPerEpoch: stepsPerEpoch,
                                    warmupEpochs: settings.warmupEpochs, schedule: settings.learningRateSchedule.rawValue,
                                    minimumRatio: settings.minimumLearningRateRatio, warmupUpdates: settings.warmupUpdates)
                                lastRate = rate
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
                                    if let auditSession = control.activeDatasetAuditDirectory() {
                                        try DatasetAuditWriter.recordMissingMapsBatch(
                                            sessionDir: auditSession,
                                            epoch: immutableInherited.epochs + epoch + 1,
                                            startOrder: prepared.offset + 1,
                                            items: prepared.items.map(\.item),
                                            crops: prepared.items.map(\.crop),
                                            size: settings.imageSize,
                                            input: prepared.input,
                                            target: prepared.target,
                                            cancellation: token
                                        )
                                    }
                                    let tStart = clock()
                                    let stepResult = try session.trainStep(input: prepared.input, target: prepared.target,
                                        batchSize: prepared.count, height: settings.imageSize, width: settings.imageSize,
                                        learningRate: rate)
                                    trainSeconds += clock() - tStart
                                    guard stepResult.loss.isFinite, stepResult.gradientNorm.isFinite else {
                                        throw LoomError("Missing-maps training produced a non-finite loss or gradient norm.")
                                    }
                                    epochLossSum += stepResult.loss * Double(prepared.count)
                                    processedCount += prepared.count
                                    stepLoss = stepResult.loss
                                    norm = stepResult.gradientNorm
                                    update += 1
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
                                        if let auditSession = control.activeDatasetAuditDirectory() {
                                            try DatasetAuditWriter.recordMissingMapsBatch(
                                                sessionDir: auditSession,
                                                epoch: immutableInherited.epochs + epoch + 1,
                                                startOrder: prepared.offset + 1,
                                                items: prepared.items.map(\.item),
                                                crops: prepared.items.map(\.crop),
                                                size: settings.imageSize,
                                                input: prepared.input,
                                                target: prepared.target,
                                                cancellation: token
                                            )
                                        }
                                        let tStart = clock()
                                        let loss = try session.train(input: prepared.input, target: prepared.target,
                                            batchSize: prepared.count, height: settings.imageSize, width: settings.imageSize,
                                            weight: Float(prepared.count) / Float(end - window))
                                        trainSeconds += clock() - tStart
                                        guard loss.isFinite else { throw LoomError("Missing-maps training produced a non-finite loss.") }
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
                                    optSeconds = clock() - oStart
                                    guard norm.isFinite else { throw LoomError("Missing-maps training produced a non-finite gradient norm.") }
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
                                    completedImages: epoch * order.count + processedCount, cycleSeconds: cycleSeconds,
                                    now: clock(), stepLoss: stepLoss, gradientNorm: norm,
                                    gpuSeconds: trainSeconds + optSeconds, waitSeconds: waitSeconds)
                                emit(.init(type: "progress",
                                    message: "Epoch \(immutableInherited.epochs + epoch + 1) of \(immutableInherited.epochs + settings.epochs) · step \(immutableInherited.updates + update) of \(immutableInherited.updates + total) · \(total - update) steps left",
                                    progress: Double(update) / Double(total), epoch: epoch + 1,
                                    loss: epochLossSum / Double(max(1, processedCount)),
                                    learningRate: rate, stepLoss: stepLoss,
                                    update: update, totalUpdates: total,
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
                            var validationLoss: Double?
                            if !validationVisits.isEmpty {
                                let valStart = clock()
                                tracker.begin(stage: .validating, index: 0, now: clock())
                                var valSum = 0.0
                                for (vIdx, vVisit) in validationVisits.enumerated() {
                                    try serviceCheckpointRequest()
                                    try token.check()
                                    try verifyItem(vVisit.item)
                                    for url in [vVisit.item.diffuse.url, vVisit.item.normal.url,
                                                vVisit.item.roughness.url, vVisit.item.depth.url] {
                                        try immutableProofs.ensure(url, cancellation: token)
                                    }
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
                                        bestEpoch = epoch + 1
                                        staleEpochs = 0
                                        bestWeights = try selectedWeights()
                                        if let bestWeights {
                                            try NativeWeights.write(bestWeights, to: bestWeightsURL, metadata: [
                                                "architecture": architecture.identifier, "dataset": datasetID,
                                                "updates": String(update + immutableInherited.updates), "seed": String(settings.seed)])
                                        }
                                    } else {
                                        staleEpochs += 1
                                    }
                                }
                            }

                            var record: [String: Any] = [
                                "epoch": epoch + 1,
                                "loss": lastLoss,
                                "learning_rate": lastRate,
                                "update": update,
                                "mean_gradient_norm": normSum / Double(max(1, epochUpdates)),
                                "peak_gradient_norm": peakNorm,
                                "clipped_updates": clippedUpdates,
                                "optimizer_updates": epochUpdates,
                                "gradient_clip_threshold": options.gradientClipThreshold(updateCount: max(0, session.updateCount - 1))
                            ]
                            record["validation_loss"] = validationLoss ?? NSNull()
                            history.append(record)

                            let stopEarly = settings.earlyStoppingPatience > 0 && staleEpochs >= settings.earlyStoppingPatience
                            cursor = ExperimentalCheckpointCursor(
                                epoch: epoch + 1,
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
                                bestLoss: bestLoss,
                                bestEpoch: bestEpoch,
                                staleEpochs: staleEpochs,
                                stoppedEarly: stopEarly
                            )
                            if (epoch + 1) % settings.checkpointEveryEpochs == 0 || epoch + 1 == settings.epochs || stopEarly {
                                automaticCheckpoint("training", epochComplete: true)
                            }
                            if logBytesWritten > TrainingLogCompactor.activeRunByteLimit {
                                logBytesWritten = TrainingLogCompactor.compactInPlace(
                                    log, at: logURL, preservingCompletedSteps: immutableInherited.updates + update
                                )
                            }
                            emit(.init(type: "epoch",
                                message: "Epoch \(immutableInherited.epochs + epoch + 1) · missing-map error \(lastLoss)\(validationLoss.map { " · val \($0)" } ?? "")",
                                epoch: epoch + 1, loss: lastLoss, validationLoss: validationLoss,
                                update: update, totalUpdates: total))
                            try serviceCheckpointRequest()
                            try writeProgress("training")
                            if stopEarly { stoppedEarly = true; break }
                        }
                        try serviceCheckpointRequest()
                    } catch is TrainingSavedStop {
                        preparation.close()
                        try? writeProgress("saved_stopped")
                        tracker.begin(stage: .stopped, now: clock())
                        emit(.init(type: "saved_stopped",
                                   message: "Training stopped after saving checkpoint at total update \(immutableInherited.updates + update)",
                                   update: update, totalUpdates: total))
                        throw TrainingSavedStop(runID: runID)
                    } catch is CancellationError {
                        preparation.close()
                        if update > 0 { try? checkpoint("cancelled", epochComplete: false) }
                        try? writeProgress("cancelled")
                        tracker.begin(stage: .stopped, now: clock())
                        emit(.init(type: "stopped", message: "Missing-maps training stopped",
                                   update: update, totalUpdates: total))
                        throw CancellationError()
                    }

                    preparation.close()
                    try token.check()
                    tracker.begin(stage: .verifyingSources, now: clock())
                    emit(.init(type: "status", message: "Verifying original material maps before export…"))
                    for item in source {
                        try serviceCheckpointRequest()
                        try verifyItem(item)
                    }
                    try immutableProofs.verifyAll(cancellation: token) { _ in try serviceCheckpointRequest() }
                    try serviceCheckpointRequest()
                    tracker.begin(stage: .exporting, now: clock())
                    let finalWeights: [String: NativeTensor]
                    if settings.exportBestWeights, let bestWeights {
                        finalWeights = bestWeights
                    } else {
                        finalWeights = try selectedWeights()
                    }
                    try NativeWeights.write(finalWeights, to: weights, metadata: [
                        "architecture": architecture.identifier, "dataset": datasetID,
                        "updates": String(update + immutableInherited.updates), "seed": String(settings.seed)])
                    let compiled = try NativeCoreML.export(weights: finalWeights, architecture: architecture,
                        imageSize: max(1024, settings.imageSize), to: coreML)
                    try? FileManager.default.removeItem(at: compiled)
                    automaticCheckpoint("completed", epochComplete: true)
                    try writeProgress("completed")
                    tracker.begin(stage: .completed, now: clock())
                    if logBytesWritten > UInt64(TrainingLogCompactor.retainedByteLimit) {
                        logBytesWritten = TrainingLogCompactor.compactInPlace(
                            log, at: logURL, preservingCompletedSteps: immutableInherited.updates + update
                        )
                    }
                    let exportEpoch = settings.exportBestWeights ? (bestEpoch ?? history.count) : history.count
                    let exportRow = exportEpoch > 0 && exportEpoch <= history.count ? history[exportEpoch - 1] : history.last
                    let exportedLoss = (exportRow?["loss"] as? Double) ?? lastLoss
                    let exportedValLoss = (exportRow?["validation_loss"] as? Double) ?? lastValidationLoss
                    return (update, exportedLoss, exportedValLoss, exportEpoch)
                }.value
            } onCancel: { token.cancel() }
        } catch {
            runMetadata.status = error is TrainingSavedStop ? "saved_stopped" : error is CancellationError ? "cancelled" : "failed"
            try? ExperimentalRunFiles.writeRunMetadata(runMetadata, to: folder)
            throw error
        }

        try token.check()
        let currentPlan = try discoverPlan()
        guard currentPlan.quadruples == source,
              stamps.allSatisfy({ FileStamp.stat($0.key.path)?.sameContent(as: $0.value) == true }) else {
            throw LoomError("Missing-maps training sources changed during training. Refresh and train again.")
        }
        runMetadata.status = "completed"
        try? ExperimentalRunFiles.writeRunMetadata(runMetadata, to: folder)
        let run = MissingMapsRun(id: runID, projectID: document.id, datasetID: datasetID, category: categoryName,
            settings: settings, createdAt: runMetadata.createdAt, materialCount: plan.materialCount,
            sourceImageCount: plan.sourceSetCount, updates: result.0 + inherited.updates,
            loss: result.1, validationLoss: result.2,
            weightsSHA256: try NativeFileHash.sha256(weights), coreMLSHA256: try NativeFileHash.sha256(coreML),
            architecture: architecture.identifier, product: architecture.mapKind,
            requestedSeed: requestedSeed, label: cleanLabel, lineage: preparedLineage,
            epochsCompleted: result.3, priorEpochs: inherited.epochs, priorUpdates: inherited.updates)
        try Task.checkCancellation()
        try encoder.encode(run).write(to: folder.appendingPathComponent("replacer.json"), options: .atomic)
        progress(.init(type: "summary", message: "Saved \(categoryName) missing-maps model · \(run.updates) updates", progress: 1))
        return run
    }

    public func replaceMissingMaps(runID: String, source: TrainingWeightSource = .model,
                                   checkpointID: String? = nil,
                                   diffuse: URL?, normal: URL?, roughness: URL?, depth: URL?,
                                   progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> MissingMapsResult {
        guard UUID(uuidString: runID) != nil else {
            throw LoomError("Choose a saved missing-maps model.")
        }
        let suppliedCount = [diffuse, normal, roughness, depth].compactMap { $0 }.count
        guard suppliedCount >= 1 else { throw LoomError("Supply at least one existing material map.") }
        guard suppliedCount < 4 else { throw LoomError("Leave at least one map empty so the model knows what to generate.") }

        let test = try beginModelTest()
        defer { endModelTest(test) }

        let folder = try ExperimentalRunFiles.runDirectory(
            runID, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.missingMapsSubdirectory
        )
        let selectedWeightsURL: URL
        let settings: MissingMapsSettings
        switch source {
        case .model:
            let run = try MissingMapsRun.load(from: folder, projectID: document.id)
            let weights = folder.appendingPathComponent("weights.safetensors")
            let coreML = folder.appendingPathComponent("replacer.mlmodel")
            try ManagedArtifactFiles.regularUnlinked(weights)
            try ManagedArtifactFiles.regularUnlinked(coreML)
            guard try NativeFileHash.sha256(weights) == run.weightsSHA256,
                  try NativeFileHash.sha256(coreML) == run.coreMLSHA256 else {
                throw LoomError("The selected missing-maps model files have changed.")
            }
            selectedWeightsURL = weights
            settings = run.settings
        case .checkpoint:
            let descriptor = try ExperimentalRunFiles.checkpointDescriptor(
                in: folder, projectID: document.id,
                expectedProduct: NativeModelProduct.missingMapsReplacer.rawValue,
                expectedArchitecture: NativeArchitecture.missingMapsCompactIdentifier,
                checkpointID: checkpointID
            )
            guard let decodedSettings = ExperimentalRunFiles.decodeSettings(MissingMapsSettings.self, from: descriptor["settings"]) else {
                throw LoomError("The selected missing-maps checkpoint is incomplete.")
            }
            let chosen = try ExperimentalRunFiles.selectWeights(
                from: folder, descriptor: descriptor,
                useEMAWeights: decodedSettings.useEMA && decodedSettings.exportEMAWeights
            )
            selectedWeightsURL = chosen.url
            settings = decodedSettings
        }

        let output = folder.appendingPathComponent("outputs/" + UUID().uuidString.lowercased(), isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)

        let architecture = try settings.architecture
        let cancellation = test.cancellation
        return try await test.run {
            try cancellation.check()
            progress(.init(type: "status", message: "Reading supplied native maps…", progress: 0.1))
            let diffImage = try diffuse.map { try NativeImages.readRGB(from: $0, cancellation: cancellation) }
            let normConv = normal.flatMap { (try? ImageMetadataStore.read($0))?.normalConvention } ?? "OpenGL"
            let normImage = try normal.map { try NativeImages.readTarget(from: $0, mapKind: "normal", normalConvention: normConv, cancellation: cancellation) }
            let roughImage = try roughness.map { try NativeImages.readTarget(from: $0, mapKind: "roughness", cancellation: cancellation) }
            let depthImage = try depth.map { try NativeImages.readTarget(from: $0, mapKind: "depth", cancellation: cancellation) }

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

            try cancellation.check()
            progress(.init(type: "status", message: "Generating missing maps at \(width) × \(height)…", progress: 0.4))
            let session = try NativeTrainingSession(architecture: architecture,
                options: NativeTrainingOptions(scalarLoss: .linearDetailV1), seed: 0,
                weights: NativeWeights.read(from: selectedWeightsURL), cancellation: cancellation)
            let predicted = try session.predict(input: input, batchSize: 1, height: height, width: width)
            guard predicted.count == 8 * area, predicted.allSatisfy(\.isFinite) else {
                throw LoomError("Missing-maps generation produced invalid pixels.")
            }

            var generated: [MapRole: URL] = [:]
            var previews: [MapRole: URL] = [:]

            if diffuse == nil {
                let slice = Array(predicted[0..<(3 * area)])
                let file = output.appendingPathComponent("diffuse.png")
                try ModelTestImage.writePNG(slice, channels: 3, width: width, height: height, to: file, clampPreview: true, cancellation: cancellation)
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
                try NativeFloatEXR.write(slice, channels: 3, width: width, height: height, to: exr, cancellation: cancellation)
                try ModelTestImage.writePNG(slice, channels: 3, width: width, height: height, to: png, clampPreview: true, cancellation: cancellation)
                generated[.normal] = exr
                previews[.normal] = png
            }
            if roughness == nil {
                let slice = Array(predicted[(6 * area)..<(7 * area)])
                let exr = output.appendingPathComponent("roughness.exr")
                let png = output.appendingPathComponent("roughness-preview.png")
                try NativeFloatEXR.write(slice, channels: 1, width: width, height: height, to: exr, cancellation: cancellation)
                try ModelTestImage.writePNG(slice, channels: 1, width: width, height: height, to: png, clampPreview: true, cancellation: cancellation)
                generated[.roughness] = exr
                previews[.roughness] = png
            }
            if depth == nil {
                let slice = Array(predicted[(7 * area)..<(8 * area)])
                let exr = output.appendingPathComponent("height.exr")
                let png = output.appendingPathComponent("height-preview.png")
                try NativeFloatEXR.write(slice, channels: 1, width: width, height: height, to: exr, cancellation: cancellation)
                try ModelTestImage.writePNG(slice, channels: 1, width: width, height: height, to: png, clampPreview: true, cancellation: cancellation)
                generated[.depth] = exr
                previews[.depth] = png
            }

            progress(.init(type: "summary", message: "Generated \(generated.count) missing map(s) at \(width) × \(height)", progress: 1))
            return MissingMapsResult(outputDirectory: output, generatedFiles: generated, previewFiles: previews, width: width, height: height)
        }
    }
}
