import Foundation
import LoomNative

public struct DiffuseGeneratorSettings: Codable, Equatable, Sendable {
    public var imageSize = 1024
    /// One selects each material's smallest usable diffuse grid; two through
    /// five also allow grids up to 2x, 4x, 8x and 16x that size. Zero keeps
    /// all local source grids.
    public var sourceResolutionLevels = 1
    public var cropsPerHighResImage = 1
    public var epochs = 50
    public var width = 32
    public var blocks = 1
    public var learningRate = 0.0002
    public var flipCrops = false
    public var cacheImagesInMemory = true
    public var imageCacheLimitMB = TrainingSettings.recommendedImageCacheLimitMB
    public var seed = -1

    public init() {}

    enum CodingKeys: String, CodingKey {
        case imageSize, sourceResolutionLevels, cropsPerHighResImage, epochs, width, blocks, learningRate
        case flipCrops, cacheImagesInMemory, imageCacheLimitMB, seed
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
        width = try c.decodeIfPresent(Int.self, forKey: .width) ?? d.width
        blocks = try c.decodeIfPresent(Int.self, forKey: .blocks) ?? d.blocks
        learningRate = try c.decodeIfPresent(Double.self, forKey: .learningRate) ?? d.learningRate
        flipCrops = try c.decodeIfPresent(Bool.self, forKey: .flipCrops)
            ?? legacy.decodeIfPresent(Bool.self, forKey: .flipHorizontal)
            ?? d.flipCrops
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
        try c.encode(width, forKey: .width)
        try c.encode(blocks, forKey: .blocks)
        try c.encode(learningRate, forKey: .learningRate)
        try c.encode(flipCrops, forKey: .flipCrops)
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
        if !(8...256).contains(width) || blocks != 1 {
            return "Channels must be 8–256 for Compact NAF v2.1."
        }
        if !learningRate.isFinite || !(0 < learningRate && learningRate <= 0.01) {
            return "Learning rate must be greater than zero and at most 0.01."
        }
        if cacheImagesInMemory && (imageCacheLimitMB < 1 || imageCacheLimitMB > Int.max / (1024 * 1024)) {
            return "Image cache limit must be a positive number of MiB."
        }
        if !(-1...Int(Int32.max)).contains(seed) {
            return "Random seed must be -1 for a new system seed, or zero to 2,147,483,647."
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

public struct DiffuseGeneratorResolutionCount: Identifiable, Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let count: Int
    public var id: String { "\(width)x\(height)" }
    public var displayName: String { "\(width.formatted()) × \(height.formatted())" }
}

public struct DiffuseGeneratorPlan: Sendable, Equatable {
    public let materialCount: Int
    public let sourceImageCount: Int
    public let visitsPerEpoch: Int
    public let resolutions: [DiffuseGeneratorResolutionCount]
    public let samples: [DiffuseGeneratorSample]

    static func visitsPerEpoch(for sample: DiffuseGeneratorSample, imageSize: Int, highResMultiplier: Int) -> Int {
        guard highResMultiplier > 1,
              sample.width > imageSize || sample.height > imageSize else { return 1 }
        return highResMultiplier
    }

    public static func plan(images: [SourceImage], datasetID: String, settings: DiffuseGeneratorSettings) -> Self {
        let active = images.filter { !$0.ignored }
        let byFolder = Dictionary(grouping: active) { $0.url.deletingLastPathComponent().standardizedFileURL }
        var selected: [DiffuseGeneratorSample] = []
        for folder in byFolder.keys.sorted(by: { $0.path < $1.path }) {
            let members = byFolder[folder]!
            let tags = Dictionary(grouping: members.compactMap(\.category), by: ImageMetadataStore.categoryID)
            guard tags.count == 1, let id = tags.keys.first,
                  let category = tags[id]?.sorted().first,
                  !category.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                continue
            }
            if !datasetID.isEmpty && id != datasetID { continue }
            let candidates = members.filter {
                $0.role == .diffuse && $0.category.map(ImageMetadataStore.categoryID) == id
                    && $0.width >= settings.imageSize && $0.height >= settings.imageSize
            }.sorted { $0.url.path < $1.url.path }
            guard !candidates.isEmpty else { continue }
            let filtered: [SourceImage]
            if settings.sourceResolutionLevels > 0 {
                let factor = 1 << (min(settings.sourceResolutionLevels, 5) - 1)
                let base = candidates.map { min($0.width, $0.height) }.min() ?? 0
                let (maximum, overflow) = base.multipliedReportingOverflow(by: factor)
                let limit = overflow ? Int.max : maximum
                filtered = candidates.filter { min($0.width, $0.height) <= limit }
            } else {
                filtered = candidates
            }
            for image in filtered {
                selected.append(DiffuseGeneratorSample(folder: folder, file: image.url, imageID: image.id,
                    category: category, categoryID: id, width: image.width, height: image.height))
            }
        }
        let materials = Set(selected.map(\.folder)).count
        let visits = selected.reduce(0) {
            $0 + visitsPerEpoch(for: $1, imageSize: settings.imageSize, highResMultiplier: settings.cropsPerHighResImage)
        }
        let grouped = Dictionary(grouping: selected) { "\($0.width)x\($0.height)" }
        let counts = grouped.values.compactMap { list -> DiffuseGeneratorResolutionCount? in
            guard let first = list.first else { return nil }
            return DiffuseGeneratorResolutionCount(width: first.width, height: first.height, count: list.count)
        }.sorted {
            let left = min($0.width, $0.height), right = min($1.width, $1.height)
            if left != right { return left < right }
            return $0.width == $1.width ? $0.height < $1.height : $0.width < $1.width
        }
        return DiffuseGeneratorPlan(materialCount: materials, sourceImageCount: selected.count,
                                    visitsPerEpoch: visits, resolutions: counts, samples: selected)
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
        var resolved = requested
        if resolved.seed == -1 { resolved.seed = Int.random(in: 0...Int(Int32.max)) }
        let settings = resolved
        let architecture = try settings.architecture
        func discoverPlan() throws -> DiffuseGeneratorPlan {
            DiffuseGeneratorPlan.plan(images: try scanImages(), datasetID: datasetID, settings: settings)
        }
        let plan = try discoverPlan()
        let source = plan.samples
        guard let category = source.first?.category else {
            throw LoomError("Choose a category with tagged diffuse maps at least \(settings.imageSize) × \(settings.imageSize).")
        }
        let stamps = try source.map { sample in
            guard let stamp = FileStamp.stat(sample.file.path) else { throw LoomError("A diffuse training source disappeared.") }
            return stamp
        }
        let epochTemplate: [DiffuseVisit] = source.indices.flatMap { sampleIndex in
            let repeats = DiffuseGeneratorPlan.visitsPerEpoch(for: source[sampleIndex], imageSize: settings.imageSize,
                                                              highResMultiplier: settings.cropsPerHighResImage)
            return (0..<repeats).map { DiffuseVisit(sampleIndex: sampleIndex, repeatIndex: $0, repeatsPerEpoch: repeats) }
        }
        let runID = UUID().uuidString.lowercased()
        let folder = projectFolder.appendingPathComponent("diffuse-generators/" + runID, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(settings).write(to: folder.appendingPathComponent("settings.json"), options: .atomic)
        let weights = folder.appendingPathComponent("weights.safetensors")
        let coreML = folder.appendingPathComponent("generator.mlmodel")
        let result = try await withTaskCancellationHandler {
            try await Task.detached(priority: .userInitiated) {
                try token.check()
                let options = try NativeTrainingOptions(optimizer: "adamw", weightDecay: 0,
                    gradientClipNorm: 1, gradientClipPolicy: "fixed",
                    scalarLoss: .linearDetailV1, emaDecay: 0.995)
                let session = try NativeTrainingSession(architecture: architecture, options: options,
                    seed: UInt64(settings.seed), cancellation: token)
                let cache = NativeImageCache(policy: settings.cacheImagesInMemory
                    ? .bounded(byteLimit: settings.imageCacheLimitMB * 1024 * 1024) : .stream)
                defer { cache.clear(); NativeImages.clearDecodedPixelCache() }
                var random = FactoryRandom(seed: UInt64(settings.seed))
                var augmentation = NativeAugmentationPlan(seed: settings.seed, cropRefresh: "per_epoch",
                                                          augmentationRefresh: "per_epoch")
                let stepsPerEpoch = epochTemplate.count
                let total = settings.epochs * stepsPerEpoch
                var lastLoss = 0.0
                progress(.init(type: "start",
                               message: "\(category) · \(plan.materialCount) materials · \(plan.sourceImageCount) diffuse maps · \(stepsPerEpoch) crops/epoch · seed \(settings.seed)",
                               progress: 0, totalUpdates: total))
                func selectedWeights() throws -> [String: NativeTensor] {
                    if session.updateCount >= 10, let ema = try session.emaWeights() { return ema }
                    return try session.weights()
                }
                func checkpoint() throws {
                    try NativeWeights.write(try selectedWeights(), to: weights, metadata: [
                        "architecture": architecture.identifier, "dataset": datasetID,
                        "updates": String(session.updateCount), "seed": String(settings.seed)])
                }
                do {
                    for epoch in 0..<settings.epochs {
                        var loss = 0.0
                        for visit in epochTemplate.shuffled(using: &random) {
                            try token.check()
                            let sample = source[visit.sampleIndex]
                            guard let current = FileStamp.stat(sample.file.path), current.sameContent(as: stamps[visit.sampleIndex]),
                                  let tag = try ImageMetadataStore.read(sample.file), tag.id == sample.imageID,
                                  tag.category.map(ImageMetadataStore.categoryID) == datasetID,
                                  tag.ignored != true, tag.role == .diffuse else {
                                throw LoomError("A diffuse source or tag changed. Refresh and train again.")
                            }
                            let rate = NativeTrainingOptions.learningRate(base: settings.learningRate,
                                step: session.updateCount, totalSteps: total, stepsPerEpoch: stepsPerEpoch,
                                warmupEpochs: 0, schedule: "cosine", minimumRatio: 0.05)
                            let crop = try augmentation.transform(sampleID: sample.imageID, epoch: epoch,
                                width: sample.width, height: sample.height, size: settings.imageSize,
                                flip: settings.flipCrops, rotate: false,
                                repeatIndex: visit.repeatIndex, repeatsPerEpoch: visit.repeatsPerEpoch)
                            let stepResult = try autoreleasepool {
                                let pair = try DiffuseFlow.trainingPair(sample, crop: crop, cache: cache,
                                    random: &random, cancellation: token)
                                return try session.trainStep(input: pair.0, target: pair.1, batchSize: 1,
                                    height: settings.imageSize, width: settings.imageSize, learningRate: rate)
                            }
                            loss += stepResult.loss
                            progress(.init(type: "step", message: "Epoch \(epoch + 1) of \(settings.epochs) · \(sample.folder.lastPathComponent)",
                                progress: 0.98 * Double(session.updateCount) / Double(total), epoch: epoch + 1,
                                learningRate: rate, stepLoss: stepResult.loss, update: session.updateCount, totalUpdates: total))
                        }
                        try checkpoint()
                        lastLoss = loss / Double(stepsPerEpoch)
                        progress(.init(type: "epoch", message: "Epoch \(epoch + 1) · velocity structure error \(lastLoss)", epoch: epoch + 1, loss: lastLoss))
                    }
                } catch is CancellationError {
                    if session.updateCount > 0 { try? checkpoint() }
                    throw CancellationError()
                }
                try token.check()
                let finalWeights = try selectedWeights()
                try NativeWeights.write(finalWeights, to: weights, metadata: [
                    "architecture": architecture.identifier, "dataset": datasetID,
                    "updates": String(session.updateCount), "seed": String(settings.seed)])
                let compiled = try NativeCoreML.export(weights: finalWeights, architecture: architecture,
                    imageSize: max(1024, settings.imageSize), to: coreML)
                try? FileManager.default.removeItem(at: compiled)
                return (session.updateCount, lastLoss)
            }.value
        } onCancel: { token.cancel() }
        try token.check()
        let currentPlan = try discoverPlan()
        guard currentPlan.samples == source, zip(source, stamps).allSatisfy({ FileStamp.stat($0.file.path)?.sameContent(as: $1) == true }) else {
            throw LoomError("Diffuse generator membership changed during training. Refresh and train again.")
        }
        let run = DiffuseGeneratorRun(id: runID, projectID: document.id, datasetID: datasetID, category: category,
            settings: settings, createdAt: .now, materialCount: plan.materialCount, sourceImageCount: plan.sourceImageCount,
            updates: result.0, loss: result.1,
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
