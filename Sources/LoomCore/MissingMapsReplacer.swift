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
    public var sourceResolutionLevels = 1
    public var cropsPerHighResImage = 1
    public var epochs = 50
    public var width = 32
    public var learningRate = 0.0002
    public var mode: MissingMapsTrainingMode = .anyMissing
    public var flipCrops = false
    public var cacheImagesInMemory = true
    public var imageCacheLimitMB = TrainingSettings.recommendedImageCacheLimitMB
    public var seed = -1

    public init() {}

    enum CodingKeys: String, CodingKey {
        case imageSize, sourceResolutionLevels, cropsPerHighResImage, epochs, width, learningRate
        case mode, flipCrops, cacheImagesInMemory, imageCacheLimitMB, seed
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
        width = try c.decodeIfPresent(Int.self, forKey: .width) ?? d.width
        learningRate = try c.decodeIfPresent(Double.self, forKey: .learningRate) ?? d.learningRate
        mode = try c.decodeIfPresent(MissingMapsTrainingMode.self, forKey: .mode) ?? d.mode
        flipCrops = try c.decodeIfPresent(Bool.self, forKey: .flipCrops) ?? d.flipCrops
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
        try c.encode(learningRate, forKey: .learningRate)
        try c.encode(mode, forKey: .mode)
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
        if !(8...256).contains(width) {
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

    static func discover(images: [SourceImage], datasetID: String, imageSize: Int, sourceResolutionLevels: Int) -> [MissingMapsQuadruple] {
        let active = images.filter { !$0.ignored }
        let byFolder = Dictionary(grouping: active) { $0.url.deletingLastPathComponent().standardizedFileURL }
        var result: [MissingMapsQuadruple] = []
        for folder in byFolder.keys.sorted(by: { $0.path < $1.path }) {
            let members = byFolder[folder]!
            let tags = Dictionary(grouping: members.compactMap(\.category), by: ImageMetadataStore.categoryID)
            guard tags.count == 1, let id = tags.keys.first,
                  let category = tags[id]?.sorted().first,
                  !category.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                continue
            }
            if !datasetID.isEmpty && id != datasetID { continue }
            let byPair = Dictionary(grouping: members, by: \.pairingKey)
            var candidates: [MissingMapsQuadruple] = []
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
                    candidates.append(MissingMapsQuadruple(folder: folder, pairingKey: key, category: category, categoryID: id,
                        diffuse: diff, normal: norms[0], roughness: roughs[0], depth: depths[0]))
                }
            }
            guard !candidates.isEmpty else { continue }
            let sorted = candidates.sorted { $0.diffuse.url.path < $1.diffuse.url.path }
            if sourceResolutionLevels > 0 {
                let factor = 1 << (min(sourceResolutionLevels, 5) - 1)
                let base = sorted.map { min($0.width, $0.height) }.min() ?? 0
                let (maximum, overflow) = base.multipliedReportingOverflow(by: factor)
                let limit = overflow ? Int.max : maximum
                result.append(contentsOf: sorted.filter { min($0.width, $0.height) <= limit })
            } else {
                result.append(contentsOf: sorted)
            }
        }
        return result
    }
}

public struct MissingMapsResolutionCount: Identifiable, Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let count: Int
    public var id: String { "\(width)x\(height)" }
    public var displayName: String { "\(width.formatted()) × \(height.formatted())" }
}

public struct MissingMapsPlan: Sendable, Equatable {
    public let materialCount: Int
    public let sourceSetCount: Int
    public let visitsPerEpoch: Int
    public let resolutions: [MissingMapsResolutionCount]
    public let quadruples: [MissingMapsQuadruple]

    static func visitsPerEpoch(for item: MissingMapsQuadruple, imageSize: Int, highResMultiplier: Int) -> Int {
        guard highResMultiplier > 1,
              item.width > imageSize || item.height > imageSize else { return 1 }
        return highResMultiplier
    }

    public static func plan(images: [SourceImage], datasetID: String, settings: MissingMapsSettings) -> Self {
        let quadruples = MissingMapsQuadruple.discover(images: images, datasetID: datasetID,
            imageSize: settings.imageSize, sourceResolutionLevels: settings.sourceResolutionLevels)
        let materials = Set(quadruples.map(\.folder)).count
        let visits = quadruples.reduce(0) {
            $0 + visitsPerEpoch(for: $1, imageSize: settings.imageSize, highResMultiplier: settings.cropsPerHighResImage)
        }
        let grouped = Dictionary(grouping: quadruples) { "\($0.width)x\($0.height)" }
        let counts = grouped.values.compactMap { list -> MissingMapsResolutionCount? in
            guard let first = list.first else { return nil }
            return MissingMapsResolutionCount(width: first.width, height: first.height, count: list.count)
        }.sorted {
            let left = min($0.width, $0.height), right = min($1.width, $1.height)
            if left != right { return left < right }
            return $0.width == $1.width ? $0.height < $1.height : $0.width < $1.width
        }
        return MissingMapsPlan(materialCount: materials, sourceSetCount: quadruples.count,
                               visitsPerEpoch: visits, resolutions: counts, quadruples: quadruples)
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

private struct MissingMapsVisit: Sendable {
    let quadrupleIndex: Int
    let repeatIndex: Int
    let repeatsPerEpoch: Int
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

        var resolved = requested
        if resolved.seed == -1 { resolved.seed = Int.random(in: 0...Int(Int32.max)) }
        let settings = resolved
        let architecture = try settings.architecture

        func discoverPlan() throws -> MissingMapsPlan {
            MissingMapsPlan.plan(images: try scanImages(), datasetID: datasetID, settings: settings)
        }
        let plan = try discoverPlan()
        let source = plan.quadruples
        guard !source.isEmpty else {
            throw LoomError("No aligned 4-map material sets (diffuse, OpenGL normal, roughness and depth) at least \(settings.imageSize) × \(settings.imageSize) were found.")
        }
        let categoryName = datasetID.isEmpty ? "All categories" : source[0].category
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
        let epochTemplate: [MissingMapsVisit] = source.indices.flatMap { idx in
            let repeats = MissingMapsPlan.visitsPerEpoch(for: source[idx], imageSize: settings.imageSize,
                                                         highResMultiplier: settings.cropsPerHighResImage)
            return (0..<repeats).map { MissingMapsVisit(quadrupleIndex: idx, repeatIndex: $0, repeatsPerEpoch: repeats) }
        }
        let runID = UUID().uuidString.lowercased()
        let folder = projectFolder.appendingPathComponent("missing-map-replacers/" + runID, isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(settings).write(to: folder.appendingPathComponent("settings.json"), options: .atomic)
        let weights = folder.appendingPathComponent("weights.safetensors")
        let coreML = folder.appendingPathComponent("replacer.mlmodel")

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
                               message: "\(categoryName) · \(plan.materialCount) materials · \(plan.sourceSetCount) aligned 4-map sets · \(stepsPerEpoch) crops/epoch · seed \(settings.seed)",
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
                            let item = source[visit.quadrupleIndex]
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
                            let rate = NativeTrainingOptions.learningRate(base: settings.learningRate,
                                step: session.updateCount, totalSteps: total, stepsPerEpoch: stepsPerEpoch,
                                warmupEpochs: 0, schedule: "cosine", minimumRatio: 0.05)
                            let crop = try augmentation.transform(sampleID: item.diffuse.id, epoch: epoch,
                                width: item.width, height: item.height, size: settings.imageSize,
                                flip: settings.flipCrops, rotate: false,
                                repeatIndex: visit.repeatIndex, repeatsPerEpoch: visit.repeatsPerEpoch)
                            let stepResult = try autoreleasepool {
                                let pair = try MissingMapsFlow.trainingPair(item, crop: crop, mode: settings.mode,
                                    cache: cache, random: &random, cancellation: token)
                                return try session.trainStep(input: pair.0, target: pair.1, batchSize: 1,
                                    height: settings.imageSize, width: settings.imageSize, learningRate: rate)
                            }
                            loss += stepResult.loss
                            progress(.init(type: "step", message: "Epoch \(epoch + 1) of \(settings.epochs) · \(item.folder.lastPathComponent)",
                                progress: 0.98 * Double(session.updateCount) / Double(total), epoch: epoch + 1,
                                learningRate: rate, stepLoss: stepResult.loss, update: session.updateCount, totalUpdates: total))
                        }
                        try checkpoint()
                        lastLoss = loss / Double(stepsPerEpoch)
                        progress(.init(type: "epoch", message: "Epoch \(epoch + 1) · missing-map error \(lastLoss)", epoch: epoch + 1, loss: lastLoss))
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
        guard currentPlan.quadruples == source,
              stamps.allSatisfy({ FileStamp.stat($0.key.path)?.sameContent(as: $0.value) == true }) else {
            throw LoomError("Missing-maps training sources changed during training. Refresh and train again.")
        }
        let run = MissingMapsRun(id: runID, projectID: document.id, datasetID: datasetID, category: categoryName,
            settings: settings, createdAt: .now, materialCount: plan.materialCount, sourceImageCount: plan.sourceSetCount,
            updates: result.0, loss: result.1,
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
