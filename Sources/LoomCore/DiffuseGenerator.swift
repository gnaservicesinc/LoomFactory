import Foundation
import LoomNative

public struct DiffuseGeneratorSettings: Codable, Equatable, Sendable {
    public var epochs = 200
    public var width = 32
    public var blocks = 1
    public var cropSize = 256
    public var samplesPerMaterial = 4
    public var learningRate = 0.0002
    public var flipHorizontal = true
    public var seed = -1
    public init() {}

    public var validationIssue: String? {
        guard (1...10000).contains(epochs), [16, 24, 32, 48].contains(width), blocks == 1,
              [128, 256, 512].contains(cropSize), (1...100).contains(samplesPerMaterial),
              (0.000001...0.01).contains(learningRate), seed >= -1 else {
            return "Use 1–10,000 epochs, 1–100 samples per material, a learning rate of 0.000001–0.01 and a seed of −1 or greater."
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

public struct DiffuseGeneratorRun: Codable, Identifiable, Sendable, Equatable {
    public let id: String
    public let projectID: String
    public let datasetID: String
    public let category: String
    public let settings: DiffuseGeneratorSettings
    public let createdAt: Date
    public let materialCount: Int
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

    static func trainingPair(_ sample: ClassifierSample, side: Int, flipHorizontal: Bool, cache: NativeImageCache,
                             random: inout FactoryRandom, cancellation: NativeCancellation) throws -> ([Float], [Float]) {
        let crop = NativeCropTransform(x: Int.random(in: 0...(sample.width - side), using: &random),
                                       y: Int.random(in: 0...(sample.height - side), using: &random), size: side)
        let image = try NativeImages.readRGBCrop(from: sample.file, crop: crop, imageCache: cache, cancellation: cancellation)
        let area = side * side
        let flip = flipHorizontal && (random.next() & 1 == 1)
        let time = logitNormalTime(random: &random)
        let noise = gaussianNoise(count: 3 * area, random: &random)
        var input = [Float](repeating: time, count: 4 * area)
        var target = [Float](repeating: 0, count: 3 * area)
        for y in 0..<side {
            for x in 0..<side {
                let srcX = flip ? (side - 1 - x) : x
                let srcPixel = y * side + srcX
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
        func samples() throws -> [ClassifierSample] {
            ClassifierSources(images: try scanImages(), minimumSize: 1024).samples.filter { $0.categoryID == datasetID }
        }
        let source = try samples()
        guard let category = source.first?.category else { throw LoomError("Choose a category with tagged native diffuse maps of at least 1K.") }
        let stamps = try source.map { sample in
            guard let stamp = FileStamp.stat(sample.file.path) else { throw LoomError("A diffuse training source disappeared.") }
            return stamp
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
                let cache = NativeImageCache(policy: .bounded(byteLimit: 512 * 1024 * 1024))
                var random = FactoryRandom(seed: UInt64(settings.seed))
                let stepsPerEpoch = settings.samplesPerMaterial * source.count
                let total = settings.epochs * stepsPerEpoch
                var lastLoss = 0.0
                progress(.init(type: "start", message: "\(category) · \(source.count) diffuse maps · seed \(settings.seed)",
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
                    for epoch in 1...settings.epochs {
                        var loss = 0.0
                        for _ in 0..<settings.samplesPerMaterial {
                            for index in source.indices.shuffled(using: &random) {
                                try token.check()
                                let sample = source[index]
                                guard let current = FileStamp.stat(sample.file.path), current.sameContent(as: stamps[index]),
                                      let tag = try ImageMetadataStore.read(sample.file), tag.id == sample.imageID,
                                      tag.category.map(ImageMetadataStore.categoryID) == datasetID,
                                      tag.ignored != true, tag.role == .diffuse else {
                                    throw LoomError("A diffuse source or tag changed. Refresh and train again.")
                                }
                                let rate = NativeTrainingOptions.learningRate(base: settings.learningRate,
                                    step: session.updateCount, totalSteps: total, stepsPerEpoch: stepsPerEpoch,
                                    warmupEpochs: 0, schedule: "cosine", minimumRatio: 0.05)
                                let pair = try DiffuseFlow.trainingPair(sample, side: settings.cropSize,
                                    flipHorizontal: settings.flipHorizontal, cache: cache,
                                    random: &random, cancellation: token)
                                let step = try session.trainStep(input: pair.0, target: pair.1, batchSize: 1, height: settings.cropSize,
                                                                 width: settings.cropSize, learningRate: rate)
                                loss += step.loss
                                progress(.init(type: "step", message: "Epoch \(epoch) of \(settings.epochs) · \(sample.folder.lastPathComponent)",
                                    progress: 0.98 * Double(session.updateCount) / Double(total), epoch: epoch,
                                    learningRate: rate, stepLoss: step.loss, update: session.updateCount, totalUpdates: total))
                            }
                        }
                        try checkpoint()
                        lastLoss = loss / Double(stepsPerEpoch)
                        progress(.init(type: "epoch", message: "Epoch \(epoch) · velocity structure error \(lastLoss)", epoch: epoch, loss: lastLoss))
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
                let compiled = try NativeCoreML.export(weights: finalWeights, architecture: architecture, imageSize: 1024, to: coreML)
                try? FileManager.default.removeItem(at: compiled)
                return (session.updateCount, lastLoss)
            }.value
        } onCancel: { token.cancel() }
        try token.check()
        guard try samples() == source, zip(source, stamps).allSatisfy({ FileStamp.stat($0.file.path)?.sameContent(as: $1) == true }) else {
            throw LoomError("Diffuse generator membership changed during training. Refresh and train again.")
        }
        let run = DiffuseGeneratorRun(id: runID, projectID: document.id, datasetID: datasetID, category: category,
            settings: settings, createdAt: .now, materialCount: source.count, updates: result.0, loss: result.1,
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
