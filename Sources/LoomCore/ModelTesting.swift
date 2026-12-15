import Foundation
import ImageIO
import LoomNative
import Metal

public struct ModelTestResult: Sendable {
    public let directory: URL
    /// The unchanged original selected by the user, including external files.
    public let inputURL: URL
    /// Canonical model output: exact Float32 OpenEXR pixels.
    public let outputURL: URL
    /// A fixed-scale sixteen-bit PNG for ordinary image viewers.
    public let previewURL: URL
    public let runID: String
    public let source: TrainingWeightSource
    public let map: MapRole
    public let width: Int
    public let height: Int
    public let tileSize: Int
    public let tileCount: Int
    public let note: String
    public let checkpointID: String?
    public let inputSHA256: String?
    public let boundaryHandling: String
    /// Frozen when these exact weights are tested, independent of later picker changes.
    public let modelName: String?
    public let epochsCompleted: Int?
    public let updatesCompleted: Int?
    public var imageCaption: String {
        let name = modelName ?? "Model"
        let weights = source == .model ? "Saved model" : "Checkpoint \(checkpointID ?? "latest")"
        let position = epochsCompleted.map { " · Epoch \($0)" } ?? ""
        let update = updatesCompleted.map { " · Update \($0)" } ?? ""
        return "\(name) · \(map.displayName) · \(weights)\(position)\(update) · Run \(runID.prefix(8))"
    }

    public init(directory: URL, inputURL: URL, outputURL: URL, runID: String, source: TrainingWeightSource,
                map: MapRole, width: Int, height: Int, tileSize: Int, tileCount: Int, note: String,
                previewURL: URL? = nil, checkpointID: String? = nil, inputSHA256: String? = nil,
                boundaryHandling: String = ModelTestBoundaryHandling.legacy.rawValue, modelName: String? = nil,
                epochsCompleted: Int? = nil, updatesCompleted: Int? = nil) {
        self.directory = directory; self.inputURL = inputURL; self.outputURL = outputURL
        self.previewURL = previewURL ?? outputURL
        self.runID = runID; self.source = source; self.map = map
        self.width = width; self.height = height; self.tileSize = tileSize; self.tileCount = tileCount; self.note = note
        self.checkpointID = checkpointID
        self.inputSHA256 = inputSHA256
        self.boundaryHandling = boundaryHandling; self.modelName = modelName
        self.epochsCompleted = epochsCompleted; self.updatesCompleted = updatesCompleted
    }
}

/// A test may borrow only its own project's running training worker. Standalone
/// tests still take the normal cross-process lease.
struct ModelTestSession: Sendable {
    let control: TrainingRunControl?
    let lease: TrainingQueueLease?
    let cancellation = NativeCancellation()

    func run<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            if let control {
                do { return try await control.betweenUpdates(token: cancellation, work: work) }
                catch is TrainingRunControl.WorkerFinished {
                    guard control.lease != nil else { throw CancellationError() }
                    try cancellation.check()
                }
            }
            return try await Task.detached(priority: .userInitiated, operation: work).value
        } onCancel: {
            cancellation.cancel()
            control?.cancelPendingTest(cancellation)
        }
    }
}

extension LoomProject {
    func beginModelTest() throws -> ModelTestSession {
        let control = activeTrainingControl
        guard !modelTestActive, !operationActive || control != nil else {
            throw LoomError("Wait for the current test or project operation to finish.")
        }
        let lease = control == nil ? try TrainingQueueLease.requireAvailable(projectFolder: projectFolder) : nil
        let test = ModelTestSession(control: control, lease: lease)
        modelTestActive = true
        if control == nil { operationActive = true; activeTraining = test.cancellation }
        return test
    }

    func endModelTest(_ test: ModelTestSession) {
        modelTestActive = false
        if activeTrainingControl == nil { operationActive = false; activeTraining = nil }
        withExtendedLifetime(test) {}
    }

    /// Tests either saved deployment weights or a checkpoint without training,
    /// changing the active export version, or importing/relabeling the image.
    public func testModel(datasetID: String, map: MapRole, runID: String, source: TrainingWeightSource,
                          inputURL: URL, checkpointID: String? = nil,
                          boundaryHandling: ModelTestBoundaryHandling = .context,
                          progress: @escaping @Sendable (TrainingEvent) -> Void) async throws -> ModelTestResult {
        let test = try beginModelTest()
        defer { endModelTest(test) }
        let model = try ModelTestSelection.load(runID: runID, source: source, datasetID: datasetID,
            map: map, projectFolder: projectFolder, projectID: document.id, checkpointID: checkpointID)
        let output = projectFolder.appendingPathComponent("model-tests/" + UUID().uuidString.lowercased(), isDirectory: true)
        return try await test.run {
            try ModelTestWorker.run(model: model, inputURL: inputURL, output: output,
                cancellation: test.cancellation, progress: progress, boundaryHandling: boundaryHandling)
        }
    }
}

struct ModelTestSelection: Sendable {
    let runID: String
    let source: TrainingWeightSource
    let datasetID: String
    let map: MapRole
    let architecture: NativeArchitecture
    let imageSize: Int
    let weightsURL: URL
    let weightsSHA256: String
    var checkpointID: String? = nil
    var modelName: String? = nil
    var epochsCompleted: Int? = nil
    var updatesCompleted: Int? = nil

    static func load(runID: String, source: TrainingWeightSource, datasetID: String, map: MapRole,
                     projectFolder: URL, projectID: String, checkpointID: String? = nil) throws -> Self {
        guard MapRole.targets.contains(map) else { throw LoomError("Choose a depth, roughness or normal model to test.") }
        let directory = try TrainingRunFiles.runDirectory(runID, projectFolder: projectFolder)
        let descriptor = try TrainingRunFiles.descriptor(at: directory, source: source, checkpointID: checkpointID)
        guard descriptor["project_id"] as? String == projectID,
              descriptor["dataset_id"] as? String == datasetID,
              descriptor["kind"] as? String == "map", descriptor["map"] as? String == map.rawValue else {
            throw LoomError("Choose saved weights from the selected dataset and map.")
        }
        let architecture = try TrainingRunFiles.nativeArchitecture(from: descriptor, map: map)
        let values = (source == .checkpoint ? descriptor["settings"] : descriptor["training"]) as? [String: Any] ?? [:]
        guard let settings = TrainingRunFiles.settings(from: values, descriptor: descriptor) else {
            throw LoomError("This saved version has no consistent native model settings.")
        }
        let path = descriptor["weights_path"] as? String ?? (source == .checkpoint ? "checkpoint.safetensors" : "")
        let weightsURL = try TrainingRunFiles.containedFile(path, directory: directory)
        let resume = try TrainingRunFiles.resume(weights: weightsURL, projectFolder: projectFolder,
            projectID: projectID, datasetID: datasetID, map: map, settings: settings, checkpointID: checkpointID)
        guard resume.source == source else { throw LoomError("The selected saved weights do not match their source.") }
        let label = try TrainingRunFiles.metadata(at: directory)?.label.trimmingCharacters(in: .whitespacesAndNewlines)
        let network = TrainingNetwork(rawValue: architecture.identifier)?.displayName ?? architecture.identifier
        let name = [label?.isEmpty == false ? label : nil, network, "\(architecture.parameterCount.formatted()) parameters"].compactMap { $0 }.joined(separator: " · ")
        let exportEpoch = values["export_epoch"] as? Int ?? values["epochs"] as? Int
        let exportedHistory = values["history"] as? [[String: Any]] ?? []
        let exportUpdate = exportedHistory.first { $0["epoch"] as? Int == exportEpoch }?["update"] as? Int
            ?? (exportEpoch == values["epochs"] as? Int ? values["updates"] as? Int : nil)
        return Self(runID: runID, source: source, datasetID: datasetID, map: map,
            architecture: architecture, imageSize: settings.imageSize,
            weightsURL: resume.weights, weightsSHA256: resume.sha256, checkpointID: descriptor["checkpoint_id"] as? String, modelName: name,
            epochsCompleted: (source == .checkpoint ? descriptor["epochs_completed"] as? Int
                : exportEpoch)
                .map { $0 + (descriptor["prior_epochs"] as? Int ?? values["prior_epochs"] as? Int ?? 0) },
            updatesCompleted: (source == .checkpoint ? descriptor["updates"] as? Int : exportUpdate)
                .map { $0 + (descriptor["prior_updates"] as? Int ?? values["prior_updates"] as? Int ?? 0) })
    }
}

/// An advisory conservative forecast, not a promise about allocator behavior.
/// Fresh width-32 forward/evaluation probes used 5.06 GB at 1K and 20.17 GB at
/// 2K. 256 bytes per width-pixel leaves headroom above both measured slopes.
enum CompactModelMemoryAdmission {
    static func forecast(width: Int, height: Int, featureWidth: Int, parameterCount: Int) -> UInt64 {
        guard width > 0, height > 0, featureWidth > 0, parameterCount >= 0 else { return .max }
        var activation = UInt64(width)
        for factor in [UInt64(height), UInt64(featureWidth), 256] {
            let product = activation.multipliedReportingOverflow(by: factor)
            guard !product.overflow else { return .max }
            activation = product.partialValue
        }
        let weights = UInt64(parameterCount).multipliedReportingOverflow(by: 12)
        guard !weights.overflow else { return .max }
        let total = activation.addingReportingOverflow(weights.partialValue)
        return total.overflow ? .max : total.partialValue
    }

    static func budget(physical: UInt64, recommendedMetal: UInt64?, allocatedMetal: UInt64) -> UInt64 {
        let machine = physical - physical / 4
        guard let recommendedMetal else { return machine }
        return min(machine, recommendedMetal > allocatedMetal ? recommendedMetal - allocatedMetal : 0)
    }
}

enum ModelTestWorker {
    typealias Predictor = (_ input: [Float], _ height: Int, _ width: Int) throws -> [Float]

    // Larger tests can crash the system even when the memory forecast fits.
    static let maximumSide = 2048

    /// An injected predictor exercises complete image/file contracts without GPU
    /// work. Shipping callers always construct the registered native network.
    static func run(model: ModelTestSelection, inputURL: URL, output: URL,
                    cancellation: NativeCancellation, progress: @escaping @Sendable (TrainingEvent) -> Void,
                    boundaryHandling: ModelTestBoundaryHandling = .context,
                    compactMemoryBudget suppliedCompactMemoryBudget: UInt64? = nil,
                    predictor suppliedPredictor: Predictor? = nil) throws -> ModelTestResult {
        defer { NativeImages.clearDecodedPixelCache() }
        try cancellation.check()
        let original = inputURL.standardizedFileURL.resolvingSymlinksInPath()
        let properties = try original.resourceValues(forKeys: [.isRegularFileKey])
        guard properties.isRegularFile == true else { throw LoomError("Choose an existing diffuse image to test.") }
        progress(.init(type: "status", message: "Reading original diffuse image…"))
        let inputHash = try NativeFactoryTraining.sha(original, cancellation: cancellation)
        guard model.weightsSHA256 == (try NativeFactoryTraining.sha(model.weightsURL, cancellation: cancellation)) else {
            throw LoomError("The selected weights changed before testing started. Choose the saved version again.")
        }
        let isWholeFieldCompact = model.architecture.isCompact && !model.architecture.isCompactV2
        // Only whole-field Compact and legacy Compact v2 require eight-pixel alignment.
        let needsGrid = isWholeFieldCompact || (model.architecture.isCompactV2 && boundaryHandling == .legacy)
        let options = [kCGImageSourceShouldCache: false] as CFDictionary
        guard let source = CGImageSourceCreateWithURL(original as CFURL, options),
              let metadata = CGImageSourceCopyPropertiesAtIndex(source, 0, options) as? [CFString: Any],
              let sourceWidth = metadata[kCGImagePropertyPixelWidth] as? Int,
              let sourceHeight = metadata[kCGImagePropertyPixelHeight] as? Int else {
            throw LoomError("Could not read the dimensions of \(original.lastPathComponent).")
        }
        func cropLength(_ length: Int) -> Int {
            let capped = min(length, maximumSide)
            return needsGrid ? capped - capped % 8 : capped
        }
        let width = cropLength(sourceWidth), height = cropLength(sourceHeight)
        if needsGrid && !model.architecture.supportsGrid(height: height, width: width) {
            throw LoomError("Compact model tests need at least 32 pixels on each side. This image is \(sourceWidth) × \(sourceHeight).")
        }
        var memoryAdmission: [String: Any]?
        if isWholeFieldCompact {
            NativeImages.clearDecodedPixelCache()
            let metal = MTLCreateSystemDefaultDevice()
            let required = CompactModelMemoryAdmission.forecast(width: width, height: height,
                featureWidth: model.architecture.width, parameterCount: model.architecture.parameterCount)
            guard required != .max else {
                throw LoomError("The compact memory forecast overflowed for these native image dimensions.")
            }
            let budget = suppliedCompactMemoryBudget ?? CompactModelMemoryAdmission.budget(physical: ProcessInfo.processInfo.physicalMemory,
                recommendedMetal: metal?.recommendedMaxWorkingSetSize, allocatedMetal: UInt64(metal?.currentAllocatedSize ?? 0))
            let exceedsBudget = required > budget
            if exceedsBudget {
                let gib = Double(1 << 30)
                progress(.init(type: "status", message: String(format: "Attempting the complete native image field. Its conservative memory forecast is %.1f GiB, above the current %.1f GiB forecast budget.", Double(required) / gib, Double(budget) / gib)))
            }
            memoryAdmission = ["kind": "conservative-forecast-advisory-v1", "forecast_bytes": required,
                "budget_bytes": budget, "attempted_over_budget": exceedsBudget,
                "bytes_per_width_pixel": 256, "bytes_per_parameter": 12]
        }
        let image = try autoreleasepool {
            try NativeImages.readCenteredRGB(from: original, sourceSize: (sourceWidth, sourceHeight),
                width: width, height: height, cancellation: cancellation)
        }
        NativeImages.clearDecodedPixelCache()
        try cancellation.check()
        let predictor: Predictor
        if let suppliedPredictor { predictor = suppliedPredictor }
        else {
            progress(.init(type: "status", message: "Loading saved \(model.source == .checkpoint ? "checkpoint" : "model")…"))
            let weights = try NativeWeights.read(from: model.weightsURL)
            let session = try NativeTrainingSession(architecture: model.architecture,
                options: NativeTrainingOptions(scalarLoss: model.architecture.isCompact ? .linearDetailV1 : .absoluteV1),
                seed: 0, weights: weights, cancellation: cancellation)
            predictor = { input, height, width in
                try session.predict(input: input, batchSize: 1, height: height, width: width)
            }
        }
        // Fixed tile dimensions bound GPU scratch use even for an 8K original.
        // Source pixels retain their native coordinates and numeric precision.
        let useWholeFieldCompact = isWholeFieldCompact
            || (model.architecture.isCompactV2 && image.width <= 1024 && image.height <= 1024
                && model.architecture.supportsGrid(height: image.height, width: image.width))
        let tileSize: Int, tileCount: Int, overlap: Int
        let stitching: String
        var contextRecord: [String: Any]?
        let pixels: [Float]
        if useWholeFieldCompact {
            // Compact v1 channel attention uses the complete field's mean.
            // Compact v2 images up to 1024x1024 also execute cleanly in a single pass.
            tileSize = max(image.width, image.height); tileCount = 1; overlap = 0
            stitching = "whole-field-v1"
            var input = [Float](repeating: 0, count: image.values.count)
            let plane = image.width * image.height
            for pixel in 0..<plane {
                if pixel % 65536 == 0 { try cancellation.check() }
                for channel in 0..<3 { input[channel * plane + pixel] = image.values[pixel * 3 + channel] }
            }
            progress(.init(type: "status", message: "Testing \(image.width) × \(image.height) pixels in one pass…"))
            pixels = try predictor(input, image.height, image.width)
            guard pixels.count == plane * model.architecture.outputChannels,
                  pixels.allSatisfy(\.isFinite) else { throw LoomError("The saved compact model produced invalid native output pixels.") }
        } else if boundaryHandling == .context {
            let (halo, phase) = try ModelTestContextPlan.halo(for: model.architecture)
            let contextTileSize = model.architecture.isCompactV2
                ? min(1024, max(320, (model.imageSize / 8) * 8))
                : min(1024, model.imageSize)
            let plan = try ModelTestContextPlan(width: image.width, height: image.height,
                tileSize: contextTileSize, halo: halo, phase: phase)
            tileSize = max(plan.inputWidth, plan.inputHeight); tileCount = plan.tiles.count; overlap = 2 * halo
            stitching = ModelTestBoundaryHandling.context.rawValue
            contextRecord = ["halo": halo, "phase_alignment": phase,
                "input_width": plan.inputWidth, "input_height": plan.inputHeight,
                "valid_core_width": plan.coreWidth, "valid_core_height": plan.coreHeight,
                "outside_image_extension": "reflect-without-endpoint-repeat",
                "source_files_modified": false, "output_resized": false]
            pixels = try ModelTestImage.predictContext(image: image, plan: plan, map: model.map,
                rawLinear: model.architecture.usesLinearOutput,
                cancellation: cancellation, progress: progress, predictor: predictor)
        } else {
            tileSize = model.architecture.isCompactV2
                ? max(32, min(1024, (model.imageSize / 8) * 8))
                : min(1024, model.imageSize)
            stitching = ModelTestBoundaryHandling.legacy.rawValue
            let plan = try ModelTestTilePlan(width: image.width, height: image.height, tileSize: tileSize)
            tileCount = plan.tiles.count; overlap = plan.overlap
            pixels = try ModelTestImage.predict(image: image, plan: plan, map: model.map,
                rawLinear: model.architecture.usesLinearOutput,
                cancellation: cancellation, progress: progress, predictor: predictor)
        }
        let statistics = try ModelTestOutputStatistics(values: pixels, cancellation: cancellation)
        let saturationNote = statistics.saturationNote(map: model.map)
        try cancellation.check()
        let parent = output.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        let staging = parent.appendingPathComponent(".pending-" + output.lastPathComponent, isDirectory: true)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: staging) }
        let name = model.map.rawValue + ".exr", previewName = model.map.rawValue + ".png"
        progress(.init(type: "status", message: "Saving \(image.width) × \(image.height) \(model.map.rawValue) output…"))
        try NativeFloatEXR.write(pixels, channels: model.architecture.outputChannels,
            width: image.width, height: image.height, to: staging.appendingPathComponent(name), cancellation: cancellation)
        try ModelTestImage.writePNG(pixels, channels: model.architecture.outputChannels,
            width: image.width, height: image.height, to: staging.appendingPathComponent(previewName),
            clampPreview: model.architecture.usesLinearOutput, cancellation: cancellation)
        try cancellation.check()
        guard inputHash == (try NativeFactoryTraining.sha(original, cancellation: cancellation)) else {
            throw LoomError("The diffuse image changed during testing. Run the test again on the completed image.")
        }
        guard model.weightsSHA256 == (try NativeFactoryTraining.sha(model.weightsURL, cancellation: cancellation)) else {
            throw LoomError("The saved weights changed during testing. Choose the version again.")
        }
        let extent: String
        if width != sourceWidth || height != sourceHeight {
            extent = "Center crop of \(width) × \(height) pixels from \(sourceWidth) × \(sourceHeight)."
        } else {
            extent = "Original \(image.width) × \(image.height) resolution."
        }
        let note = (saturationNote.map { $0 + " " } ?? "") + extent + " "
            + (useWholeFieldCompact
                ? "One complete native field with raw linear output. "
                : boundaryHandling == .context
                    ? "\(tileCount) context tiles. Border-affected margins are discarded. Temporary context beyond the image is reflected. Original files and pixel scale are unchanged. "
                    : "\(tileCount) overlapping native tile\(tileCount == 1 ? "" : "s"). Legacy overlap blending includes tile-border predictions. ")
            + (model.map == .normal && !model.architecture.usesLinearOutput
                ? (boundaryHandling == .context ? "OpenGL normal vectors are normalized after valid-core assembly. "
                    : "OpenGL normal vectors are normalized after blending. ") : "")
            + "The canonical EXR stores the Float32 prediction values without clamping or normalization. "
            + (model.architecture.usesLinearOutput ? "The PNG preview clamps to [0,1] before 16-bit quantization, without per-output normalization."
                : "The PNG preview uses fixed [0,1] values quantized to 16 bits, without per-output normalization.")
        try NativeFactoryTraining.writeJSON(["schema": "loom-factory-model-test-v1", "run_id": model.runID,
            "checkpoint_id": model.checkpointID as Any? ?? NSNull(), "model_name": model.modelName as Any? ?? NSNull(),
            "epochs_completed": model.epochsCompleted as Any? ?? NSNull(), "updates_completed": model.updatesCompleted as Any? ?? NSNull(),
            "weight_source": model.source.rawValue, "dataset_id": model.datasetID, "map": model.map.rawValue,
            "architecture": model.architecture.identifier, "input_path": original.path, "input_sha256": inputHash,
            "weights_sha256": model.weightsSHA256, "output_path": name,
            "output_format": "openexr", "output_component_type": "float32", "output_bits_per_channel": 32,
            "output_channels": model.map == .normal ? ["R", "G", "B"] : ["Y"],
            "output_value_transform": "none", "preview_path": previewName, "preview_format": "png",
            "preview_bits_per_channel": 16, "preview_value_range": [0, 1],
            "output_statistics": statistics.record,
            "output_diagnostic": saturationNote as Any? ?? NSNull(),
            "width": image.width, "height": image.height, "tile_size": tileSize, "tile_count": tileCount,
            "overlap": overlap, "stitching": stitching, "context": contextRecord as Any? ?? NSNull(),
            "normal_output_transform": model.map == .normal && !model.architecture.usesLinearOutput
                ? (boundaryHandling == .context ? "unit-normalize-after-valid-core" : "unit-normalize-after-blending") : "none",
            "head_activation": model.architecture.descriptor["head_activation"] as? String ?? (model.architecture.usesLinearOutput ? "linear" : "sigmoid"),
            "memory_admission": memoryAdmission as Any? ?? NSNull(),
            "normal_convention": model.map == .normal ? "OpenGL" as Any : NSNull(),
            "created_at": ISO8601DateFormatter().string(from: .now), "note": note],
            to: staging.appendingPathComponent("test.json"))
        try cancellation.check()
        try FileManager.default.moveItem(at: staging, to: output)
        let result = ModelTestResult(directory: output, inputURL: original, outputURL: output.appendingPathComponent(name),
            runID: model.runID, source: model.source, map: model.map, width: image.width, height: image.height,
            tileSize: tileSize, tileCount: tileCount, note: note, previewURL: output.appendingPathComponent(previewName),
            checkpointID: model.checkpointID, inputSHA256: inputHash, boundaryHandling: stitching, modelName: model.modelName,
            epochsCompleted: model.epochsCompleted, updatesCompleted: model.updatesCompleted)
        progress(.init(type: "completed", message: "Saved \(image.width) × \(image.height) \(model.map.rawValue) output", progress: 1))
        return result
    }
}
