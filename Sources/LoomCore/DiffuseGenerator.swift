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
    public var checkpointEveryEpochs = 1
    public var useEMA = true
    public var emaDecay = 0.995
    public var exportEMAWeights = true
    public var cacheImagesInMemory = true
    public var imageCacheLimitMB = TrainingSettings.recommendedImageCacheLimitMB
    public var seed = -1

    public init() {}

    /// Seeds Diffuse Generator defaults from the project's Training tab settings,
    /// keeping all local resolution levels (unless 16K/level 5 is explicitly selected).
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
        case shuffleEachEpoch, flipCrops, augmentationRefresh, device, checkpointEveryEpochs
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
    public var totalSampleCount: Int { trainingCount }
    public var excludedCount: Int { eligibleCount - trainingCount }
    public let trainingMaterialCount: Int
    public var unavailableMaterialCount: Int { sourceMaterialCount - trainingMaterialCount }
    /// Total distinct selected material folders.
    public var materialCount: Int { trainingMaterialCount }
    /// Total selected diffuse source images.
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

    static func visitsPerEpoch(for sample: DiffuseGeneratorSample, imageSize: Int, highResMultiplier: Int) -> Int {
        TrainingSelectionMath.visitsPerEpoch(width: sample.width, height: sample.height,
                                             imageSize: imageSize, highResMultiplier: highResMultiplier)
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
        let selectedMaterials = Set(selected.map(\.folder)).count
        let trainVisits = selected.reduce(0) {
            $0 + visitsPerEpoch(for: $1, imageSize: settings.imageSize, highResMultiplier: settings.cropsPerHighResImage)
        }
        let batches = settings.batchesPerEpoch(pairCount: trainVisits)
        let steps = settings.optimizerStepsPerEpoch(pairCount: trainVisits)
        let resolutionRows = TrainingSelectionMath.resolutionBreakdown(sourceImages: uniqueSources,
            eligible: eligible, training: selected, validation: [],
            dimensions: { ($0.width, $0.height) })
        return DiffuseGeneratorPlan(categoryImageCount: sourceImageTotal, sourceMaterialCount: sourceMaterials,
            ignoredSourceImageCount: ignoredCount, eligibleCount: eligible.count, eligibleMaterialCount: eligibleMaterials,
            trainingCount: selected.count, trainingMaterialCount: selectedMaterials,
            epochTrainingVisits: trainVisits,
            trainingSampleVisits: TrainingSelectionMath.plannedVisits(trainVisits, epochs: settings.epochs),
            batchesPerEpoch: batches, totalBatches: TrainingSelectionMath.plannedVisits(batches, epochs: settings.epochs),
            optimizerStepsPerEpoch: steps, totalOptimizerUpdates: TrainingSelectionMath.plannedVisits(steps, epochs: settings.epochs),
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
                expectedProduct: NativeModelProduct.diffuseGenerator.rawValue,
                expectedArchitecture: NativeArchitecture.diffuseFlowIdentifier
            )
            let latestCheckpoint = checkpointVersions.first
            let runMeta = ExperimentalRunFiles.loadRunMetadata(
                DiffuseGeneratorSettings.self, in: entry, projectID: projectID,
                expectedProduct: NativeModelProduct.diffuseGenerator.rawValue
            )
            guard run != nil || latestCheckpoint != nil || runMeta != nil else { return nil }

            let latestCheckpointJSON = try? ExperimentalRunFiles.checkpointDescriptor(
                in: entry, projectID: projectID,
                expectedProduct: NativeModelProduct.diffuseGenerator.rawValue,
                expectedArchitecture: NativeArchitecture.diffuseFlowIdentifier
            )
            let progressJSON = TrainingRunFiles.optionalJSON(entry.appendingPathComponent("progress.json"))
            let requestJSON = TrainingRunFiles.optionalJSON(entry.appendingPathComponent("request.json"))
            let settingsFile = ExperimentalRunFiles.decodeSettings(
                DiffuseGeneratorSettings.self,
                from: (try? Data(contentsOf: entry.appendingPathComponent("settings.json")))
                    .flatMap { try? JSONSerialization.jsonObject(with: $0) }
            )
            guard let resolvedSettings = run?.settings
                ?? ExperimentalRunFiles.decodeSettings(DiffuseGeneratorSettings.self, from: latestCheckpointJSON?["settings"])
                ?? runMeta?.settings
                ?? settingsFile else { return nil }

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

    func slotID(for samples: [DiffuseGeneratorSample]) -> String {
        let id = samples[sampleIndex].imageID
        return repeatsPerEpoch > 1 ? "\(id)#\(repeatIndex)" : id
    }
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
            expectedProduct: NativeModelProduct.diffuseGenerator.rawValue,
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
            expectedProduct: NativeModelProduct.diffuseGenerator.rawValue,
            expectedArchitecture: NativeArchitecture.diffuseFlowIdentifier,
            checkpointID: checkpointID
        )
        let localUpdates = descriptor["updates"] as? Int ?? 0
        let priorUpdates = descriptor["prior_updates"] as? Int ?? 0
        let totalUpdates = localUpdates + priorUpdates
        guard totalUpdates > 0 else {
            throw LoomError("This checkpoint has no completed training updates to use as a model.")
        }
        guard let settings = ExperimentalRunFiles.decodeSettings(DiffuseGeneratorSettings.self, from: descriptor["settings"]),
              let datasetID = descriptor["dataset_id"] as? String,
              let category = descriptor["dataset_name"] as? String,
              datasetID == ImageMetadataStore.categoryID(category) else {
            throw LoomError("This checkpoint has incomplete diffuse generator settings.")
        }
        let architecture = try settings.architecture
        let useEMA = settings.useEMA && settings.exportEMAWeights
        let selected = try ExperimentalRunFiles.selectWeights(from: original, descriptor: descriptor, useEMAWeights: useEMA)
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
                let tensors = try NativeWeights.read(from: weightsURL)
                progress(.init(type: "status", message: "Exporting diffuse generator checkpoint as a model…"))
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

                let run = DiffuseGeneratorRun(
                    id: newID, projectID: projectID, datasetID: datasetID, category: category,
                    settings: settings, createdAt: createdAt, materialCount: materialCount,
                    sourceImageCount: sourceImageCount, updates: totalUpdates, loss: loss,
                    weightsSHA256: weightsSHA, coreMLSHA256: coreMLSHA,
                    architecture: architecture.identifier, product: architecture.mapKind,
                    sampler: DiffuseFlow.identifier, requestedSeed: requestedSeed,
                    label: exportLabel, lineage: lineage,
                    epochsCompleted: localEpochs, priorEpochs: priorEpochs, priorUpdates: priorUpdates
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
                                      progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> DiffuseGeneratorRun {
        guard !operationActive else { throw LoomError("Finish the current operation before training a diffuse generator.") }
        let lease = try TrainingQueueLease.requireAvailable(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }

        let runID = UUID().uuidString.lowercased()
        let token = NativeCancellation()
        let control = TrainingRunControl(runID: runID, lease: lease)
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
            resolved.width = parentRun.settings.width
            resolved.blocks = parentRun.settings.blocks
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
                parentID, projectFolder: projectFolder, subdirectory: ExperimentalRunFiles.diffuseSubdirectory
            )
            let descriptor = try ExperimentalRunFiles.checkpointDescriptor(
                in: parentFolder, projectID: document.id,
                expectedProduct: NativeModelProduct.diffuseGenerator.rawValue,
                expectedArchitecture: NativeArchitecture.diffuseFlowIdentifier
            )
            guard descriptor["dataset_id"] as? String == datasetID,
                  let savedSettings = ExperimentalRunFiles.decodeSettings(DiffuseGeneratorSettings.self, from: descriptor["settings"]) else {
                throw LoomError("The selected checkpoint does not match this diffuse generator category.")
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
            resolved.blocks = savedSettings.blocks
            preparedWeights = try NativeWeights.read(from: weightsFile)
            preparedLineage = TrainingLineage(parentRunID: parentID, source: .checkpoint, weightsSHA256: actualHash)
            sourceKind = .checkpoint
            sourceRunID = parentID
            sourceDescriptor = descriptor
            sourceDescriptorSettings = descriptor["settings"] as? [String: Any]
            sourceCheckpointDescriptor = descriptor

            if requestedSeed != -1,
               let savedJSON = sourceDescriptorSettings,
               let optPath = descriptor["optimizer_path"] as? String,
               let optSHA = descriptor["optimizer_sha256"] as? String {
                let optimizerKeys = [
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

        func discoverPlan() throws -> DiffuseGeneratorPlan {
            DiffuseGeneratorPlan.plan(images: try scanImages(), datasetID: datasetID, settings: settings)
        }
        let plan = DiffuseGeneratorPlan.plan(images: initialSnapshot.images, datasetID: datasetID, settings: settings)
        guard !plan.training.isEmpty, let category = plan.training.first?.category else {
            throw LoomError("Choose a category with tagged diffuse maps at least \(settings.imageSize) × \(settings.imageSize).")
        }

        let trainingSamples = plan.training
        var initialStamps: [URL: FileStamp] = [:]
        for sample in trainingSamples {
            guard let stamp = FileStamp.stat(sample.file.path) else { throw LoomError("A diffuse training source disappeared.") }
            initialStamps[sample.file] = stamp
        }
        let stamps = initialStamps
        let epochTemplate: [DiffuseVisit] = trainingSamples.indices.flatMap { sampleIndex in
            let repeats = DiffuseGeneratorPlan.visitsPerEpoch(for: trainingSamples[sampleIndex], imageSize: settings.imageSize,
                                                              highResMultiplier: settings.cropsPerHighResImage)
            return (0..<repeats).map { DiffuseVisit(sampleIndex: sampleIndex, repeatIndex: $0, repeatsPerEpoch: repeats) }
        }
        let proofEntries: [(label: String, urls: [URL])] = trainingSamples.map {
            (label: "\($0.imageID)|\($0.width)x\($0.height)", urls: [$0.file])
        }
        let proofs = try NativeSourceProofStore(urls: trainingSamples.map(\.file), cancellation: token)

        var restoredCursor: ExperimentalCheckpointCursor? = nil
        var restoredDescriptor: [String: Any]? = nil
        if preparedOptimizerState != nil,
           let descriptor = sourceCheckpointDescriptor,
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
                throw LoomError("The diffuse source maps changed since this checkpoint. Continue exported model weights or start with random seed −1.")
            }
            let effectiveBatch = settings.effectiveBatchSize
            let stepsPerEpoch = plan.optimizerStepsPerEpoch
            let validSlots = Set(epochTemplate.map { $0.slotID(for: trainingSamples) })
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
        }

        let cleanLabel = runLabel.trimmingCharacters(in: .whitespacesAndNewlines)
        let folder = projectFolder.appendingPathComponent("diffuse-generators/" + runID, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(settings).write(to: folder.appendingPathComponent("settings.json"), options: .atomic)
        let weights = folder.appendingPathComponent("weights.safetensors")
        let coreML = folder.appendingPathComponent("generator.mlmodel")

        var runMetadata = ExperimentalRunMetadataFile(
            projectID: document.id, runID: runID, product: architecture.mapKind,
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
            "product": architecture.mapKind,
            "architecture": architecture.identifier,
            "dataset_id": datasetID,
            "display_name": category,
            "material_count": plan.materialCount,
            "source_image_count": plan.sourceImageCount,
            "requested_seed": requestedSeed,
            "settings": settingsDict,
            "samples": trainingSamples.map { ["id": $0.imageID, "file": $0.file.path] }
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
        let immutableInherited = try SendableContinuationSnapshot(inherited)
        let settingsDictData = try JSONSerialization.data(withJSONObject: settingsDict)
        let versionJSONData = try JSONSerialization.data(withJSONObject: versionJSON)

        let result: (Int, Double, Int)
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
                    let cropBytesPerBatch = max(1, settings.batchSize * settings.imageSize * settings.imageSize * 28)
                    let prepDepth = min(16, max(2, (256 * 1024 * 1024) / cropBytesPerBatch))
                    let preparation = NativePreparationPipeline<DiffusePreparedBatch>(cancellation: token, capacity: prepDepth)
                    defer { preparation.close(); cache.clear(); NativeImages.clearDecodedPixelCache() }

                    let stepsPerEpoch = plan.optimizerStepsPerEpoch
                    let total = plan.totalOptimizerUpdates
                    let paramCount = settings.parameterCount()
                    let effectiveBatch = settings.effectiveBatchSize
                    let useEMAWeights = settings.useEMA && settings.exportEMAWeights

                    var tracker = TrainingProgressTracker(totalEpochs: settings.epochs,
                        trainingImages: epochTemplate.count, validationImages: 0,
                        stepsPerEpoch: stepsPerEpoch, checkpointEveryEpochs: settings.checkpointEveryEpochs,
                        startSeconds: clock())

                    var update = immutableCursor != nil ? restoredUpdatesCount : 0
                    var history: [[String: Any]] = immutableCursor != nil ? restoredLocalHistory : []
                    var lastLoss = (history.last?["loss"] as? Double) ?? 0.0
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
                                epoch: event.epoch.map { $0 + priorEpochs }, loss: event.loss, validationLoss: nil,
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

                    emit(.init(type: "start",
                        message: "\(category) · \(plan.trainingMaterialCount) materials · \(plan.trainingCount) diffuse maps · \(epochTemplate.count) crops/epoch · \(stepsPerEpoch) updates/epoch · seed \(settings.seed)",
                        progress: total > 0 ? Double(update) / Double(total) : 0,
                        update: update, totalUpdates: total,
                        parameterCount: paramCount, effectiveBatchSize: effectiveBatch))

                    func verifySample(_ sample: DiffuseGeneratorSample) throws {
                        guard let expected = immutableStamps[sample.file],
                              let current = FileStamp.stat(sample.file.path), current.sameContent(as: expected),
                              let tag = try ImageMetadataStore.read(sample.file), tag.id == sample.imageID,
                              tag.category.map(ImageMetadataStore.categoryID) == datasetID,
                              tag.ignored != true, tag.role == .diffuse else {
                            throw LoomError("A diffuse source or tag changed. Refresh and train again.")
                        }
                        try immutableProofs.check(sample.file)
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
                        let startEpoch = immutableCursor?.epoch ?? 0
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
                            var pendingBatches: [([DiffusePreparedBatchItem], [Int], Int)] = []

                            for window in stride(from: firstWindow, to: order.count, by: effectiveBatch) {
                                let end = min(window + effectiveBatch, order.count)
                                for offset in stride(from: window, to: end, by: settings.batchSize) {
                                    let sliceEnd = min(offset + settings.batchSize, end)
                                    let slice = Array(order[offset..<sliceEnd])
                                    let items: [DiffusePreparedBatchItem]
                                    if restoring != nil {
                                        items = slice.enumerated().map { idx, visit in
                                            let globalIdx = offset + idx
                                            return DiffusePreparedBatchItem(
                                                sample: trainingSamples[visit.sampleIndex],
                                                crop: epochCrops[globalIdx],
                                                seed: epochSampleSeeds[globalIdx]
                                            )
                                        }
                                    } else {
                                        items = try slice.map { visit in
                                            let sample = trainingSamples[visit.sampleIndex]
                                            let crop = try augmentation.transform(
                                                sampleID: sample.imageID, epoch: epoch,
                                                width: sample.width, height: sample.height, size: settings.imageSize,
                                                flip: settings.flipCrops, rotate: false,
                                                repeatIndex: visit.repeatIndex, repeatsPerEpoch: visit.repeatsPerEpoch
                                            )
                                            let itemSeed = random.next()
                                            epochCrops.append(crop)
                                            epochSampleSeeds.append(itemSeed)
                                            return DiffusePreparedBatchItem(sample: sample, crop: crop, seed: itemSeed)
                                        }
                                    }
                                    pendingBatches.append((items, slice.map(\.sampleIndex), offset))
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
                                    sourceFingerprint: fingerprint ?? ""
                                )
                            }
                            updateCursor(nextWindow: firstWindow)
                            try serviceCheckpointRequest()

                            var nextPrepIndex = 0
                            func submitNextIfAvailable() throws {
                                guard nextPrepIndex < pendingBatches.count else { return }
                                let entry = pendingBatches[nextPrepIndex]
                                nextPrepIndex += 1
                                let items = entry.0, indices = entry.1, imageSize = settings.imageSize
                                try preparation.submit { workerCancel in
                                    for item in items { try immutableProofs.ensure(item.sample.file, cancellation: workerCancel) }
                                    return try DiffusePreparedBatch.prepare(
                                        items: items, sampleIndices: indices,
                                        imageSize: imageSize, cache: cache, cancellation: workerCancel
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
                            let record: [String: Any] = [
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
                            history.append(record)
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
                                sourceFingerprint: fingerprint ?? ""
                            )
                            if (epoch + 1) % settings.checkpointEveryEpochs == 0 || epoch + 1 == settings.epochs {
                                automaticCheckpoint("training", epochComplete: true)
                            }
                            if logBytesWritten > TrainingLogCompactor.activeRunByteLimit {
                                logBytesWritten = TrainingLogCompactor.compactInPlace(
                                    log, at: logURL, preservingCompletedSteps: immutableInherited.updates + update
                                )
                            }
                            emit(.init(type: "epoch",
                                message: "Epoch \(immutableInherited.epochs + epoch + 1) · velocity structure error \(lastLoss)",
                                epoch: epoch + 1, loss: lastLoss,
                                update: update, totalUpdates: total))
                            try serviceCheckpointRequest()
                            try writeProgress("training")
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
                        emit(.init(type: "stopped", message: "Diffuse generator training stopped",
                                   update: update, totalUpdates: total))
                        throw CancellationError()
                    }

                    preparation.close()
                    try token.check()
                    tracker.begin(stage: .verifyingSources, now: clock())
                    emit(.init(type: "status", message: "Verifying original diffuse maps before export…"))
                    for sample in trainingSamples {
                        try serviceCheckpointRequest()
                        try verifySample(sample)
                    }
                    try immutableProofs.verifyAll(cancellation: token) { _ in try serviceCheckpointRequest() }
                    try serviceCheckpointRequest()
                    tracker.begin(stage: .exporting, now: clock())
                    let finalWeights = try selectedWeights()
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
                    return (update, lastLoss, history.count)
                }.value
            } onCancel: { token.cancel() }
        } catch {
            runMetadata.status = error is TrainingSavedStop ? "saved_stopped" : error is CancellationError ? "cancelled" : "failed"
            try? ExperimentalRunFiles.writeRunMetadata(runMetadata, to: folder)
            throw error
        }

        try token.check()
        let currentPlan = try discoverPlan()
        guard currentPlan.samples == trainingSamples,
              stamps.allSatisfy({ FileStamp.stat($0.key.path)?.sameContent(as: $0.value) == true }) else {
            throw LoomError("Diffuse generator membership changed during training. Refresh and train again.")
        }
        runMetadata.status = "completed"
        try? ExperimentalRunFiles.writeRunMetadata(runMetadata, to: folder)
        let run = DiffuseGeneratorRun(id: runID, projectID: document.id, datasetID: datasetID, category: category,
            settings: settings, createdAt: runMetadata.createdAt, materialCount: plan.materialCount,
            sourceImageCount: plan.sourceImageCount, updates: result.0 + inherited.updates, loss: result.1,
            weightsSHA256: try NativeFileHash.sha256(weights), coreMLSHA256: try NativeFileHash.sha256(coreML),
            architecture: architecture.identifier, product: architecture.mapKind, sampler: DiffuseFlow.identifier,
            requestedSeed: requestedSeed, label: cleanLabel, lineage: preparedLineage,
            epochsCompleted: result.2, priorEpochs: inherited.epochs, priorUpdates: inherited.updates)
        try Task.checkCancellation()
        try encoder.encode(run).write(to: folder.appendingPathComponent("generator.json"), options: .atomic)
        progress(.init(type: "summary", message: "Saved \(category) diffuse generator · \(run.updates) updates", progress: 1))
        return run
    }

    public func generateDiffuse(runID: String, source: TrainingWeightSource = .model,
                                checkpointID: String? = nil,
                                seed: Int, size: Int, steps: Int,
                                progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> URL {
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
        let settings: DiffuseGeneratorSettings
        let category: String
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
            selectedWeightsURL = weights
            settings = run.settings
            category = run.category
        case .checkpoint:
            let descriptor = try ExperimentalRunFiles.checkpointDescriptor(
                in: folder, projectID: document.id,
                expectedProduct: NativeModelProduct.diffuseGenerator.rawValue,
                expectedArchitecture: NativeArchitecture.diffuseFlowIdentifier,
                checkpointID: checkpointID
            )
            guard let decodedSettings = ExperimentalRunFiles.decodeSettings(DiffuseGeneratorSettings.self, from: descriptor["settings"]),
                  let name = descriptor["dataset_name"] as? String else {
                throw LoomError("The selected diffuse generator checkpoint is incomplete.")
            }
            let chosen = try ExperimentalRunFiles.selectWeights(
                from: folder, descriptor: descriptor,
                useEMAWeights: decodedSettings.useEMA && decodedSettings.exportEMAWeights
            )
            selectedWeightsURL = chosen.url
            settings = decodedSettings
            category = name
        }

        let number = seed == -1 ? Int.random(in: 0...Int(Int32.max)) : seed
        let output = folder.appendingPathComponent("samples", isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let file = output.appendingPathComponent("diffuse-\(size)-\(steps)-\(number)-\(UUID().uuidString.prefix(6)).png")
        let architecture = try settings.architecture
        let cancellation = test.cancellation
        try await test.run {
            let session = try NativeTrainingSession(architecture: architecture,
                options: NativeTrainingOptions(scalarLoss: .linearDetailV1), seed: 0,
                weights: NativeWeights.read(from: selectedWeightsURL), cancellation: cancellation)
            let rgb = try DiffuseFlow.generate(session: session, seed: number, side: size, steps: steps,
                                               cancellation: cancellation, progress: progress)
            try cancellation.check()
            try ModelTestImage.writePNG(rgb, channels: 3, width: size, height: size, to: file, cancellation: cancellation)
        }
        progress(.init(type: "summary", message: "Saved \(category) · seed \(number) · \(size) × \(size) · 16-bit PNG", progress: 1))
        return file
    }
}
