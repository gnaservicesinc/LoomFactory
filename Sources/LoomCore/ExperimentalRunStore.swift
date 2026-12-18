import CryptoKit
import Foundation
import LoomNative

public struct ExperimentalCheckpointRevision: Identifiable, Sendable, Equatable {
    public var id: String { directory.path + (revisionID.map { "#" + $0 } ?? "") }
    public let revisionID: String?
    public let runID: String
    public let directory: URL
    public let status: String
    public let epochsCompleted: Int
    public let priorEpochsCompleted: Int
    public let updatesCompleted: Int
    public let priorUpdatesCompleted: Int
    public let loss: Double?
    public let validationLoss: Double?
    public let restoresOptimizer: Bool
    public let hasEMAWeights: Bool
    public let hasBestWeights: Bool
    public let trainingElapsedSeconds: Double?
    public let savedAt: Date
    public let weightsPath: String
    public let weightsSHA256: String
    public let emaWeightsPath: String?
    public let emaWeightsSHA256: String?
    public let bestWeightsPath: String?
    public let bestWeightsSHA256: String?
    public let optimizerPath: String?
    public let optimizerSHA256: String?
    public let stage: String?

    public var totalEpochsCompleted: Int { saturatingAdd(epochsCompleted, priorEpochsCompleted) }
    public var totalUpdatesCompleted: Int { saturatingAdd(updatesCompleted, priorUpdatesCompleted) }

    public init(revisionID: String?, runID: String, directory: URL, status: String,
                epochsCompleted: Int, priorEpochsCompleted: Int,
                updatesCompleted: Int, priorUpdatesCompleted: Int,
                loss: Double?, validationLoss: Double?,
                restoresOptimizer: Bool, hasEMAWeights: Bool, hasBestWeights: Bool,
                trainingElapsedSeconds: Double?, savedAt: Date,
                weightsPath: String, weightsSHA256: String,
                emaWeightsPath: String?, emaWeightsSHA256: String?,
                bestWeightsPath: String?, bestWeightsSHA256: String?,
                optimizerPath: String?, optimizerSHA256: String?,
                stage: String? = nil) {
        self.revisionID = revisionID
        self.runID = runID
        self.directory = directory
        self.status = status
        self.epochsCompleted = epochsCompleted
        self.priorEpochsCompleted = priorEpochsCompleted
        self.updatesCompleted = updatesCompleted
        self.priorUpdatesCompleted = priorUpdatesCompleted
        self.loss = loss
        self.validationLoss = validationLoss
        self.restoresOptimizer = restoresOptimizer
        self.hasEMAWeights = hasEMAWeights
        self.hasBestWeights = hasBestWeights
        self.trainingElapsedSeconds = trainingElapsedSeconds
        self.savedAt = savedAt
        self.weightsPath = weightsPath
        self.weightsSHA256 = weightsSHA256
        self.emaWeightsPath = emaWeightsPath
        self.emaWeightsSHA256 = emaWeightsSHA256
        self.bestWeightsPath = bestWeightsPath
        self.bestWeightsSHA256 = bestWeightsSHA256
        self.optimizerPath = optimizerPath
        self.optimizerSHA256 = optimizerSHA256
        self.stage = stage
    }

    private func saturatingAdd(_ a: Int, _ b: Int) -> Int {
        let (result, overflow) = max(0, a).addingReportingOverflow(max(0, b))
        return overflow ? Int.max : result
    }
}

public struct ExperimentalEpochMetric: Codable, Sendable, Equatable {
    public let epoch: Int
    public let loss: Double?
    public let validationLoss: Double?
    public let learningRate: Double?
    public let update: Int?
    public let meanGradientNorm: Double?
    public let peakGradientNorm: Double?
    public let clippedUpdates: Int?
    public let optimizerUpdates: Int?
    public let gradientClipThreshold: Double?

    public init(epoch: Int, loss: Double? = nil, validationLoss: Double? = nil,
                learningRate: Double? = nil, update: Int? = nil,
                meanGradientNorm: Double? = nil, peakGradientNorm: Double? = nil,
                clippedUpdates: Int? = nil, optimizerUpdates: Int? = nil,
                gradientClipThreshold: Double? = nil) {
        self.epoch = epoch
        self.loss = loss
        self.validationLoss = validationLoss
        self.learningRate = learningRate
        self.update = update
        self.meanGradientNorm = meanGradientNorm
        self.peakGradientNorm = peakGradientNorm
        self.clippedUpdates = clippedUpdates
        self.optimizerUpdates = optimizerUpdates
        self.gradientClipThreshold = gradientClipThreshold
    }
}

struct ExperimentalRunMetadataFile<Settings: Codable & Sendable>: Codable, Sendable {
    var schema = "loom-factory-experimental-run-version-v1"
    let projectID: String
    let runID: String
    let product: String
    let datasetID: String
    let category: String
    let label: String
    let createdAt: Date
    let settings: Settings
    let requestedSeed: Int?
    let lineage: TrainingLineage?
    var status: String
}

struct ExperimentalDisplayMetadata: Codable, Sendable {
    var schema = "loom-factory-experimental-run-metadata-v1"
    let projectID: String
    var versions: [Entry] = []

    struct Entry: Codable, Sendable {
        let runID: String
        let name: String
        let notes: String
    }
}

struct ExperimentalCheckpointCursor: Codable, Sendable {
    var epoch: Int
    var nextWindow: Int
    var order: [String]
    var crops: [NativeCropTransform]
    var sampleSeeds: [UInt64]
    var epochLoss: Double
    var processedCount: Int
    var epochUpdates: Int
    var clippedUpdates: Int
    var gradientNormSum: Double
    var peakGradientNorm: Double
    var augmentation: NativeAugmentationPlan
    var randomState: UInt64
    var sourceFingerprint: String
    var bestLoss: Double? = nil
    var bestEpoch: Int? = nil
    var staleEpochs: Int = 0
    var stoppedEarly: Bool? = nil
    var stage: String? = nil
}

struct SendableContinuationSnapshot: Sendable {
    let rowsData: Data
    let summaryData: Data
    let epochs: Int
    let updates: Int
    let images: Int
    let elapsedSeconds: Double
    let restoredRunElapsedSeconds: Double

    init(_ history: TrainingContinuationHistory) throws {
        self.rowsData = try JSONSerialization.data(withJSONObject: history.rows)
        self.summaryData = try JSONSerialization.data(withJSONObject: history.json)
        self.epochs = history.epochs
        self.updates = history.updates
        self.images = history.images
        self.elapsedSeconds = history.elapsedSeconds
        self.restoredRunElapsedSeconds = history.restoredRunElapsedSeconds
    }

    func decodeRows() -> [[String: Any]] {
        (try? JSONSerialization.jsonObject(with: rowsData) as? [[String: Any]]) ?? []
    }

    func decodeSummary() -> [String: Any] {
        (try? JSONSerialization.jsonObject(with: summaryData) as? [String: Any]) ?? [:]
    }
}

enum ExperimentalRunFiles {
    static let diffuseSubdirectory = "diffuse-generators"
    static let missingMapsSubdirectory = "missing-map-replacers"

    static func root(projectFolder: URL, subdirectory: String) -> URL {
        projectFolder.appendingPathComponent(subdirectory, isDirectory: true)
    }

    static func runDirectory(_ id: String, projectFolder: URL, subdirectory: String) throws -> URL {
        guard UUID(uuidString: id) != nil, TrainingRunFiles.validRunID(id) else {
            throw LoomError("Choose a saved run from this source project.")
        }
        let directory = root(projectFolder: projectFolder, subdirectory: subdirectory)
            .appendingPathComponent(id, isDirectory: true)
        return try ownedRun(directory, projectFolder: projectFolder, subdirectory: subdirectory)
    }

    @discardableResult
    static func ownedRun(_ directory: URL, projectFolder: URL, subdirectory: String) throws -> URL {
        let container = root(projectFolder: projectFolder, subdirectory: subdirectory)
            .standardizedFileURL.resolvingSymlinksInPath()
        let canonical = directory.standardizedFileURL.resolvingSymlinksInPath()
        let properties = try directory.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard canonical.deletingLastPathComponent() == container,
              properties.isDirectory == true,
              properties.isSymbolicLink != true,
              directory.standardizedFileURL.path == canonical.path else {
            throw LoomError("The saved weights must belong to an unchanged run in this source project.")
        }
        return canonical
    }

    static func encodeDictionary<T: Encodable>(_ value: T) throws -> [String: Any] {
        let data = try JSONEncoder().encode(value)
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw LoomError("The training settings could not be serialized.")
        }
        return object
    }

    static func decodeSettings<T: Decodable>(_ type: T.Type, from object: Any?) -> T? {
        guard let dict = object as? [String: Any],
              JSONSerialization.isValidJSONObject(dict),
              let data = try? JSONSerialization.data(withJSONObject: dict) else { return nil }
        return try? JSONDecoder().decode(T.self, from: data)
    }

    static func writeJSON(_ value: [String: Any], to url: URL) throws {
        guard JSONSerialization.isValidJSONObject(value) else {
            throw LoomError("The training descriptor contains an invalid or non-finite value; its previous saved version was preserved.")
        }
        try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys, .prettyPrinted])
            .write(to: url, options: .atomic)
    }

    static func loadRunMetadata<Settings: Codable & Sendable>(_ type: Settings.Type, in directory: URL,
                                                              projectID: String, expectedProduct: String) -> ExperimentalRunMetadataFile<Settings>? {
        loadRunMetadata(type, in: directory, projectID: projectID, expectedProducts: [expectedProduct])
    }

    static func loadRunMetadata<Settings: Codable & Sendable>(_ type: Settings.Type, in directory: URL,
                                                              projectID: String, expectedProducts: Set<String>) -> ExperimentalRunMetadataFile<Settings>? {
        let file = directory.appendingPathComponent("run-version.json")
        guard (try? TrainingRunFiles.containedFile("run-version.json", directory: directory)) != nil,
              let metadata = try? JSONDecoder().decode(ExperimentalRunMetadataFile<Settings>.self, from: Data(contentsOf: file)),
              metadata.schema == "loom-factory-experimental-run-version-v1",
              metadata.runID == directory.lastPathComponent,
              metadata.projectID == projectID,
              expectedProducts.contains(metadata.product) else { return nil }
        return metadata
    }

    static func writeRunMetadata<Settings: Codable & Sendable>(_ metadata: ExperimentalRunMetadataFile<Settings>, to directory: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(metadata).write(to: directory.appendingPathComponent("run-version.json"), options: .atomic)
    }

    static func loadDisplayMetadata(projectFolder: URL, subdirectory: String, projectID: String) throws -> ExperimentalDisplayMetadata {
        let file = root(projectFolder: projectFolder, subdirectory: subdirectory)
            .appendingPathComponent("run-metadata.json")
        guard FileManager.default.fileExists(atPath: file.path) else {
            return ExperimentalDisplayMetadata(projectID: projectID)
        }
        try ManagedArtifactFiles.regularUnlinked(file)
        let decoded = try JSONDecoder().decode(ExperimentalDisplayMetadata.self, from: Data(contentsOf: file))
        guard decoded.schema == "loom-factory-experimental-run-metadata-v1",
              decoded.projectID == projectID,
              decoded.versions.allSatisfy({ UUID(uuidString: $0.runID) != nil && TrainingRunFiles.validRunID($0.runID) }),
              Set(decoded.versions.map(\.runID)).count == decoded.versions.count else {
            throw LoomError("The saved run names and notes do not belong to this source project.")
        }
        return decoded
    }

    static func saveDisplayMetadata(_ metadata: ExperimentalDisplayMetadata, projectFolder: URL, subdirectory: String) throws {
        let container = root(projectFolder: projectFolder, subdirectory: subdirectory)
        try FileManager.default.createDirectory(at: container, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(metadata).write(to: container.appendingPathComponent("run-metadata.json"), options: .atomic)
    }

    static func checkpointDescriptor(in directory: URL, projectID: String, expectedProduct: String,
                                     expectedArchitecture: String, checkpointID: String? = nil) throws -> [String: Any] {
        try checkpointDescriptor(in: directory, projectID: projectID,
                                 expectedProducts: [expectedProduct],
                                 expectedArchitectures: [expectedArchitecture],
                                 checkpointID: checkpointID)
    }

    static func checkpointDescriptor(in directory: URL, projectID: String, expectedProducts: Set<String>,
                                     expectedArchitectures: Set<String>, checkpointID: String? = nil) throws -> [String: Any] {
        let filename = try checkpointID.map(CheckpointArchive.filename) ?? "checkpoint.json"
        let file = try TrainingRunFiles.containedFile(filename, directory: directory)
        guard let value = TrainingRunFiles.optionalJSON(file),
              value["schema"] as? String == "loom-factory-checkpoint-v1",
              value["project_id"] as? String == projectID,
              let product = value["product"] as? String, expectedProducts.contains(product),
              let architecture = value["architecture"] as? String, expectedArchitectures.contains(architecture),
              checkpointID == nil || value["checkpoint_id"] as? String == checkpointID else {
            throw LoomError("This saved checkpoint is incomplete or uses an unsupported format.")
        }
        return value
    }

    static func loadCheckpointRevisions(in directory: URL, projectID: String,
                                        expectedProduct: String, expectedArchitecture: String) -> [ExperimentalCheckpointRevision] {
        loadCheckpointRevisions(in: directory, projectID: projectID,
                                expectedProducts: [expectedProduct],
                                expectedArchitectures: [expectedArchitecture])
    }

    static func loadCheckpointRevisions(in directory: URL, projectID: String,
                                        expectedProducts: Set<String>, expectedArchitectures: Set<String>) -> [ExperimentalCheckpointRevision] {
        guard let files = try? CheckpointArchive.descriptors(in: directory) else { return [] }
        let runID = directory.lastPathComponent
        let iso = ISO8601DateFormatter()
        var seen: Set<String> = []
        return files.compactMap { path -> ExperimentalCheckpointRevision? in
            let filename = path.lastPathComponent
            let revisionIDFromName: String? = filename == "checkpoint.json" ? nil : String(filename.dropFirst("checkpoint-".count).dropLast(".json".count))
            guard let descriptor = try? checkpointDescriptor(in: directory, projectID: projectID,
                    expectedProducts: expectedProducts, expectedArchitectures: expectedArchitectures,
                    checkpointID: revisionIDFromName) else { return nil }
            if filename != "checkpoint.json" {
                guard let id = descriptor["checkpoint_id"] as? String,
                      (try? CheckpointArchive.filename(id)) == filename else { return nil }
            }
            guard let weightsPath = descriptor["weights_path"] as? String,
                  (try? TrainingRunFiles.containedFile(weightsPath, directory: directory)) != nil,
                  let weightsSHA256 = descriptor["weights_sha256"] as? String else { return nil }
            let revisionID = descriptor["checkpoint_id"] as? String
            let identity = revisionID ?? "latest"
            guard seen.insert(identity).inserted else { return nil }

            let emaPath = descriptor["ema_weights_path"] as? String
            let emaSHA = descriptor["ema_weights_sha256"] as? String
            let validEMA = emaPath != nil && emaSHA != nil
                && (try? TrainingRunFiles.containedFile(emaPath!, directory: directory)) != nil

            let bestPath = descriptor["best_weights_path"] as? String
            let bestSHA = descriptor["best_weights_sha256"] as? String
            let validBest = bestPath != nil && bestSHA != nil
                && (try? TrainingRunFiles.containedFile(bestPath!, directory: directory)) != nil

            let optPath = descriptor["optimizer_path"] as? String
            let optSHA = descriptor["optimizer_sha256"] as? String
            let validOpt = optPath != nil && optSHA != nil
                && (try? TrainingRunFiles.containedFile(optPath!, directory: directory)) != nil

            let history = descriptor["history"] as? [[String: Any]] ?? []
            let latestLoss = (descriptor["latest_loss"] as? Double) ?? (history.last?["loss"] as? Double)
            let latestValLoss = (descriptor["latest_validation_loss"] as? Double) ?? (history.last?["validation_loss"] as? Double)
            let savedAt = (descriptor["saved_at"] as? String).flatMap { iso.date(from: $0) }
                ?? (try? path.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate)
                ?? .distantPast
            let elapsed = (descriptor["elapsed_seconds"] as? Double).map {
                $0 + (descriptor["prior_duration_seconds"] as? Double ?? 0)
            }

            return ExperimentalCheckpointRevision(
                revisionID: revisionID,
                runID: runID,
                directory: directory,
                status: descriptor["status"] as? String ?? "saved",
                epochsCompleted: descriptor["epochs_completed"] as? Int ?? 0,
                priorEpochsCompleted: descriptor["prior_epochs"] as? Int ?? 0,
                updatesCompleted: descriptor["updates"] as? Int ?? 0,
                priorUpdatesCompleted: descriptor["prior_updates"] as? Int ?? 0,
                loss: latestLoss,
                validationLoss: latestValLoss,
                restoresOptimizer: validOpt,
                hasEMAWeights: validEMA,
                hasBestWeights: validBest,
                trainingElapsedSeconds: elapsed,
                savedAt: savedAt,
                weightsPath: weightsPath,
                weightsSHA256: weightsSHA256,
                emaWeightsPath: validEMA ? emaPath : nil,
                emaWeightsSHA256: validEMA ? emaSHA : nil,
                bestWeightsPath: validBest ? bestPath : nil,
                bestWeightsSHA256: validBest ? bestSHA : nil,
                optimizerPath: validOpt ? optPath : nil,
                optimizerSHA256: validOpt ? optSHA : nil,
                stage: descriptor["stage"] as? String
            )
        }.sorted {
            if $0.totalUpdatesCompleted != $1.totalUpdatesCompleted {
                return $0.totalUpdatesCompleted > $1.totalUpdatesCompleted
            }
            return $0.savedAt > $1.savedAt
        }
    }

    static func combineHistory(progress: [String: Any]?, checkpoint: [String: Any]?,
                               runDetails: [String: Any]?) -> (rows: [ExperimentalEpochMetric], priorEpochs: Int, priorUpdates: Int) {
        let local = progress?["history"] as? [[String: Any]]
            ?? runDetails?["history"] as? [[String: Any]]
            ?? checkpoint?["history"] as? [[String: Any]]
            ?? []
        let prior = progress?["prior_history"] as? [[String: Any]]
            ?? runDetails?["prior_history"] as? [[String: Any]]
            ?? checkpoint?["prior_history"] as? [[String: Any]]
            ?? []
        let priorEpochs = progress?["prior_epochs"] as? Int
            ?? runDetails?["prior_epochs"] as? Int
            ?? checkpoint?["prior_epochs"] as? Int
            ?? 0
        let priorUpdates = progress?["prior_updates"] as? Int
            ?? runDetails?["prior_updates"] as? Int
            ?? checkpoint?["prior_updates"] as? Int
            ?? 0

        let priorMetrics = prior.enumerated().map { index, row in
            metric(from: row, defaultEpoch: index + 1, epochOffset: 0, updateOffset: 0)
        }
        let localMetrics = local.enumerated().map { index, row in
            metric(from: row, defaultEpoch: index + 1, epochOffset: priorEpochs, updateOffset: priorUpdates)
        }
        return (priorMetrics + localMetrics, priorEpochs, priorUpdates)
    }

    private static func metric(from row: [String: Any], defaultEpoch: Int,
                               epochOffset: Int, updateOffset: Int) -> ExperimentalEpochMetric {
        let epoch = (row["epoch"] as? Int ?? defaultEpoch) + epochOffset
        let rawUpdate = row["update"] as? Int ?? row["updates"] as? Int
        return ExperimentalEpochMetric(
            epoch: epoch,
            loss: row["loss"] as? Double,
            validationLoss: row["validation_loss"] as? Double,
            learningRate: row["learning_rate"] as? Double,
            update: rawUpdate.map { $0 + updateOffset },
            meanGradientNorm: row["mean_gradient_norm"] as? Double,
            peakGradientNorm: row["peak_gradient_norm"] as? Double,
            clippedUpdates: row["clipped_updates"] as? Int,
            optimizerUpdates: row["optimizer_updates"] as? Int,
            gradientClipThreshold: row["gradient_clip_threshold"] as? Double
        )
    }

    static func settingsCompatible(_ saved: [String: Any], current: [String: Any], keys: [String]? = nil) -> Bool {
        let executionOnly: Set<String> = [
            "checkpointEveryEpochs", "requestedSeed", "cacheImagesInMemory", "imageCacheLimitMB",
            "exportEMAWeights", "validationCropsPerImage", "exportLinearEXR",
            "checkpoint_every_epochs", "requested_seed", "cache_images_in_memory",
            "image_cache_limit_mb", "export_ema_weights", "validation_crops_per_image", "export_linear_exr"
        ]
        let selected = keys ?? current.keys.filter { !executionOnly.contains($0) }
        var saved = saved
        if saved["visitsPerResolution"] == nil && current["visitsPerResolution"] != nil {
            saved["visitsPerResolution"] = [String: Int]()
        }
        let lhs = Dictionary(uniqueKeysWithValues: selected.compactMap { key in saved[key].map { (key, $0) } })
        let rhs = Dictionary(uniqueKeysWithValues: selected.compactMap { key in current[key].map { (key, $0) } })
        return NSDictionary(dictionary: lhs).isEqual(to: rhs)
    }

    static func selectWeights(from folder: URL, descriptor: [String: Any], useEMAWeights: Bool,
                              preferBestValidation: Bool = false) throws -> (url: URL, sha256: String, usedEMA: Bool, usedBest: Bool) {
        if preferBestValidation,
           let bestPath = descriptor["best_weights_path"] as? String,
           let bestSHA = descriptor["best_weights_sha256"] as? String {
            let bestURL = try TrainingRunFiles.containedFile(bestPath, directory: folder)
            guard try TrainingRunFiles.sha256(bestURL) == bestSHA else {
                throw LoomError("The saved best-validation weights checksum changed. Choose another checkpoint.")
            }
            return (bestURL, bestSHA, useEMAWeights, true)
        }
        if useEMAWeights,
           let emaPath = descriptor["ema_weights_path"] as? String,
           let emaSHA = descriptor["ema_weights_sha256"] as? String {
            let emaURL = try TrainingRunFiles.containedFile(emaPath, directory: folder)
            guard try TrainingRunFiles.sha256(emaURL) == emaSHA else {
                throw LoomError("The saved EMA weights checksum changed. Choose another checkpoint.")
            }
            return (emaURL, emaSHA, true, false)
        }
        guard let weightsPath = descriptor["weights_path"] as? String,
              let weightsSHA = descriptor["weights_sha256"] as? String else {
            throw LoomError("This checkpoint is missing its saved weights checksum.")
        }
        let weightsURL = try TrainingRunFiles.containedFile(weightsPath, directory: folder)
        guard try TrainingRunFiles.sha256(weightsURL) == weightsSHA else {
            throw LoomError("The saved checkpoint weights checksum changed. Choose another checkpoint.")
        }
        return (weightsURL, weightsSHA, false, false)
    }

    static func deleteRuns(runIDs: [String], projectFolder: URL, projectID: String,
                           subdirectory: String, expectedProduct: String, completedFilename: String,
                           operationActive: Bool, hasActiveTraining: Bool, processRunning: Bool,
                           moveToTrash: @Sendable (URL) throws -> URL?) throws -> TrainingRunDeletion {
        try deleteRuns(runIDs: runIDs, projectFolder: projectFolder, projectID: projectID,
                       subdirectory: subdirectory, expectedProducts: [expectedProduct],
                       completedFilename: completedFilename, operationActive: operationActive,
                       hasActiveTraining: hasActiveTraining, processRunning: processRunning,
                       moveToTrash: moveToTrash)
    }

    static func deleteRuns(runIDs: [String], projectFolder: URL, projectID: String,
                           subdirectory: String, expectedProducts: Set<String>, completedFilename: String,
                           operationActive: Bool, hasActiveTraining: Bool, processRunning: Bool,
                           moveToTrash: @Sendable (URL) throws -> URL?) throws -> TrainingRunDeletion {
        guard !operationActive, !hasActiveTraining, !processRunning else {
            throw LoomError("Finish or stop the current project operation before deleting saved runs.")
        }
        let ids = Array(Set(runIDs)).sorted()
        guard !ids.isEmpty else { return TrainingRunDeletion(runIDs: [], trashURLs: []) }
        try validateDirectoryRoot(projectFolder)
        let lease = try TrainingQueueLease.requireExclusive(projectFolder: projectFolder)
        defer { withExtendedLifetime(lease) {} }
        let container = root(projectFolder: projectFolder, subdirectory: subdirectory)
        if FileManager.default.fileExists(atPath: container.path) {
            try validateDirectoryRoot(container)
        }
        let folders = try ids.map { id -> URL in
            let folder = try runDirectory(id, projectFolder: projectFolder, subdirectory: subdirectory)
            try validateRunForDeletion(folder, projectFolder: projectFolder, subdirectory: subdirectory,
                                       projectID: projectID, expectedProducts: expectedProducts,
                                       completedFilename: completedFilename)
            return folder
        }
        var removed: [String] = []
        var trash: [URL] = []
        var failure: Error?
        for folder in folders {
            do {
                try validateRunForDeletion(folder, projectFolder: projectFolder, subdirectory: subdirectory,
                                           projectID: projectID, expectedProducts: expectedProducts,
                                           completedFilename: completedFilename)
                if let destination = try moveToTrash(folder) { trash.append(destination) }
                removed.append(folder.lastPathComponent)
            } catch {
                failure = error
                break
            }
        }
        TrainingRunFiles.clearCache()
        ManagedArtifactFiles.clearCache()
        if let failure { throw failure }
        return TrainingRunDeletion(runIDs: removed, trashURLs: trash)
    }

    private static func validateDirectoryRoot(_ folder: URL) throws {
        let properties = try folder.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard properties.isDirectory == true,
              properties.isSymbolicLink != true,
              folder.standardizedFileURL == folder.standardizedFileURL.resolvingSymlinksInPath() else {
            throw LoomError("The saved runs folder was replaced by a link. Reopen the source folder before deleting runs.")
        }
    }

    private static func validateRunForDeletion(_ folder: URL, projectFolder: URL, subdirectory: String,
                                               projectID: String, expectedProducts: Set<String>,
                                               completedFilename: String) throws {
        _ = try ownedRun(folder, projectFolder: projectFolder, subdirectory: subdirectory)
        var verifiedOwner = false
        var verifiedProduct = false

        let runVersionURL = folder.appendingPathComponent("run-version.json")
        if FileManager.default.fileExists(atPath: runVersionURL.path) {
            _ = try TrainingRunFiles.containedFile("run-version.json", directory: folder)
            guard let raw = try JSONSerialization.jsonObject(with: Data(contentsOf: runVersionURL)) as? [String: Any],
                  raw["projectID"] as? String == projectID,
                  let product = raw["product"] as? String, expectedProducts.contains(product),
                  raw["runID"] as? String == folder.lastPathComponent else {
                throw LoomError("This run belongs to another source project or product.")
            }
            verifiedOwner = true
            verifiedProduct = true
        }

        for name in ["request.json", "checkpoint.json", completedFilename] {
            let file = folder.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: file.path) else { continue }
            _ = try TrainingRunFiles.containedFile(name, directory: folder)
            guard let descriptor = try JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any] else {
                throw LoomError("The run identity could not be read safely.")
            }
            let owner = (descriptor["project_id"] as? String) ?? (descriptor["projectID"] as? String)
            if let owner {
                guard owner == projectID else {
                    throw LoomError("This run belongs to another source project.")
                }
                verifiedOwner = true
            }
            if let product = descriptor["product"] as? String {
                guard expectedProducts.contains(product) else {
                    throw LoomError("Only runs for this tool can be deleted here.")
                }
                verifiedProduct = true
            }
        }

        guard verifiedOwner, verifiedProduct else {
            throw LoomError("Choose a saved run owned by this source project.")
        }

        guard let entries = FileManager.default.enumerator(at: folder, includingPropertiesForKeys: [.isSymbolicLinkKey], options: []) else {
            throw LoomError("The saved run could not be checked before deletion.")
        }
        for case let entry as URL in entries {
            guard try entry.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink != true else {
                throw LoomError("This run contains a link. Remove the link before deleting the run.")
            }
        }
    }
}
