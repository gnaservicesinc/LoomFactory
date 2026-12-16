import CryptoKit
import Foundation
import LoomNative

public enum TrainingStart: Sendable, Equatable {
    case fresh
    case checkpoint(runID: String)
    case model(runID: String)
}

public enum TrainingWeightSource: String, Codable, Sendable, Equatable {
    case checkpoint, model
}

public struct TrainingLineage: Codable, Sendable, Equatable {
    public let parentRunID: String
    public let source: TrainingWeightSource
    public let weightsSHA256: String
    public init(parentRunID: String, source: TrainingWeightSource, weightsSHA256: String) {
        self.parentRunID = parentRunID; self.source = source; self.weightsSHA256 = weightsSHA256
    }
}

public struct TrainingMetric: Sendable, Equatable {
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
    public let scalarLoss: NativeScalarLoss?
    public init(epoch: Int, loss: Double? = nil, validationLoss: Double? = nil,
                learningRate: Double? = nil, update: Int? = nil, meanGradientNorm: Double? = nil,
                peakGradientNorm: Double? = nil, clippedUpdates: Int? = nil, optimizerUpdates: Int? = nil,
                gradientClipThreshold: Double? = nil, scalarLoss: NativeScalarLoss? = nil) {
        self.epoch = epoch; self.loss = loss; self.validationLoss = validationLoss
        self.learningRate = learningRate; self.update = update
        self.meanGradientNorm = meanGradientNorm; self.peakGradientNorm = peakGradientNorm
        self.clippedUpdates = clippedUpdates; self.optimizerUpdates = optimizerUpdates
        self.gradientClipThreshold = gradientClipThreshold
        self.scalarLoss = scalarLoss
    }
}

/// One immutable run directory. Its checkpoint can differ from the best weights exported by that run.
public struct ModelVersion: Identifiable, Sendable, Equatable {
    public let id: String
    public let directory: URL
    public let datasetID: String
    public let datasetName: String
    public let map: MapRole
    public let status: String
    public let createdAt: Date
    public let label: String
    public let notes: String
    public let inheritedEpochs: Int
    public let settings: TrainingSettings?
    public let checkpoint: TrainingCheckpoint?
    public let checkpointVersions: [TrainingCheckpoint]
    public let artifact: ModelArtifact?
    public let history: [TrainingMetric]
    public let lineage: TrainingLineage?
    public let isActive: Bool
    public let isApproved: Bool
    public let approvalIsStale: Bool
    /// The recorded run settings, including optimizer and data selection.
    public var savedSettings: TrainingSettings? { settings }
    public var exportedEpochsCompleted: Int { (artifact?.epochs ?? 0) + inheritedEpochs }
    public init(id: String, directory: URL, datasetID: String, datasetName: String, map: MapRole,
                status: String, createdAt: Date = .now, label: String = "", settings: TrainingSettings? = nil,
                checkpoint: TrainingCheckpoint? = nil, artifact: ModelArtifact? = nil,
                history: [TrainingMetric] = [], lineage: TrainingLineage? = nil, isActive: Bool = false,
                isApproved: Bool = false, approvalIsStale: Bool = false, notes: String = "", inheritedEpochs: Int = 0,
                checkpointVersions: [TrainingCheckpoint] = []) {
        self.id = id; self.directory = directory; self.datasetID = datasetID; self.datasetName = datasetName
        self.map = map; self.status = status; self.createdAt = createdAt; self.label = label; self.notes = notes
        self.inheritedEpochs = inheritedEpochs
        self.settings = settings; self.checkpoint = checkpoint; self.artifact = artifact
        self.checkpointVersions = checkpointVersions.isEmpty ? checkpoint.map { [$0] } ?? [] : checkpointVersions
        self.history = history; self.lineage = lineage; self.isActive = isActive
        self.isApproved = isApproved; self.approvalIsStale = approvalIsStale
    }
}

struct TrainingRunMetadata: Codable, Sendable {
    var schema = "loom-factory-run-version-v1"
    let projectID: String
    let runID: String
    let datasetID: String
    let map: MapRole
    let label: String
    let createdAt: Date
    let settings: TrainingSettings
    let lineage: TrainingLineage?
    var status: String
}

struct TrainingResume: Sendable {
    let weights: URL
    let sha256: String
    let runID: String
    let source: TrainingWeightSource
}

struct CachedRunVersionEntry: Sendable {
    var stamp: [String: FileStamp]
    var projectID: String
    var artifact: ModelArtifact?
    var checkpoint: TrainingCheckpoint?
    var datasetID: String
    var datasetName: String
    var map: MapRole
    var recordedStatus: String
    var createdAt: Date
    var defaultLabel: String
    var settings: TrainingSettings?
    var history: [TrainingMetric]
    var lineage: TrainingLineage?
    var inheritedEpochs: Int
    var checkpointVersions: [TrainingCheckpoint]
}

struct ModelSelection: Codable {
    var schema = "loom-factory-model-selection-v1"
    let projectID: String
    var models: [Entry]
    struct Entry: Codable {
        let datasetID: String
        let map: MapRole
        let runID: String
    }
}

extension LoomProject {
    public func modelVersions(datasetID: String? = nil, map: MapRole? = nil) throws -> [ModelVersion] {
        try loadModelVersions(artifacts: loadArtifacts(), checkpoints: loadCheckpoints()).filter {
            (datasetID == nil || $0.datasetID == datasetID) && (map == nil || $0.map == map)
        }
    }

    /// Changes only which completed version the next package export will contain.
    public func selectModelVersion(runID: String, datasetID: String, map: MapRole) throws {
        guard !operationActive else { throw LoomError("Finish or stop the current project operation before changing the exported model.") }
        try activateModelVersion(runID: runID, datasetID: datasetID, map: map)
    }

    public func selectedModelArtifact(datasetID: String, map: MapRole) throws -> ModelArtifact? {
        try selectedModelArtifact(datasetID: datasetID, map: map, artifacts: loadArtifacts())
    }

    func selectedModelArtifact(datasetID: String, map: MapRole, artifacts: [ModelArtifact]) throws -> ModelArtifact? {
        let selection = try loadModelSelection()
        let candidates = artifacts.filter { $0.kind == "map" && $0.datasetID == datasetID && $0.map == map }.sorted { $0.createdAt > $1.createdAt }
        if let chosen = selection.models.first(where: { $0.datasetID == datasetID && $0.map == map }) {
            guard let artifact = candidates.first(where: { $0.directory.lastPathComponent == chosen.runID }) else {
                throw LoomError("The selected \(map.displayName.lowercased()) version is missing. Choose another saved version before exporting.")
            }
            return artifact
        }
        // Projects created before selection was introduced keep their latest-completed export behavior.
        return candidates.first
    }

    func activateModelVersion(runID: String, datasetID: String, map: MapRole) throws {
        guard MapRole.targets.contains(map),
              let artifact = try loadArtifacts().first(where: { $0.kind == "map" && $0.datasetID == datasetID &&
                  $0.map == map && $0.directory.lastPathComponent == runID }) else {
            throw LoomError("Choose a completed model version from this dataset and map.")
        }
        try TrainingRunFiles.validateArtifact(artifact, projectFolder: projectFolder, projectID: document.id)
        var selection = try loadModelSelection()
        selection.models.removeAll { $0.datasetID == datasetID && $0.map == map }
        selection.models.append(.init(datasetID: datasetID, map: map, runID: runID))
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(selection).write(to: projectFolder.appendingPathComponent("model-selection.json"), options: .atomic)
    }

    private func runDirectoryStamp(for folder: URL) -> [String: FileStamp]? {
        guard let folderStamp = FileStamp.lstat(folder.path),
              let entries = try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil) else {
            return nil
        }
        var stamps: [String: FileStamp] = ["": folderStamp]
        stamps.reserveCapacity(entries.count + 1)
        for entry in entries {
            let name = entry.lastPathComponent
            if name == "training.log" { continue }
            guard let stamp = FileStamp.lstat(entry.path) else { return nil }
            stamps[name] = stamp
        }
        return stamps
    }

    func loadModelVersions(artifacts: [ModelArtifact], checkpoints: [TrainingCheckpoint]) throws -> [ModelVersion] {
        let runs = projectFolder.appendingPathComponent("runs", isDirectory: true)
        guard FileManager.default.fileExists(atPath: runs.path) else {
            runVersionCache.removeAll()
            return []
        }
        let selection = try loadModelSelection()
        let management = try loadModelManagement()
        let displayMetadata = try loadModelVersionMetadata()
        let folders = try FileManager.default.contentsOfDirectory(at: runs, includingPropertiesForKeys: nil)
        var nextCache: [String: CachedRunVersionEntry] = [:]
        nextCache.reserveCapacity(folders.count)
        let versions = folders.compactMap { folder -> ModelVersion? in
            guard (try? TrainingRunFiles.ownedRun(folder, projectFolder: projectFolder)) != nil else { return nil }
            let checkpoint = checkpoints.first { $0.directory == folder }
            let artifact = artifacts.first { $0.kind == "map" && $0.directory == folder }
            let preStamp = runDirectoryStamp(for: folder)
            let base: CachedRunVersionEntry
            if let preStamp,
               let cached = runVersionCache[folder.path],
               cached.stamp == preStamp,
               cached.projectID == document.id,
               cached.artifact == artifact,
               cached.checkpoint == checkpoint {
                nextCache[folder.path] = cached
                base = cached
            } else {
                let metadata = try? TrainingRunFiles.metadata(at: folder)
                let model = TrainingRunFiles.optionalJSON(folder.appendingPathComponent("model.json"))
                let savedCheckpoint = TrainingRunFiles.optionalJSON(folder.appendingPathComponent("checkpoint.json"))
                let request = TrainingRunFiles.optionalJSON(folder.appendingPathComponent("request.json"))
                let descriptors = [model, savedCheckpoint, request].compactMap { $0 }
                guard metadata?.projectID == document.id || descriptors.contains(where: { $0["project_id"] as? String == document.id }) else { return nil }
                // Do not surface a run copied from a different source project as local history.
                guard descriptors.allSatisfy({ ($0["project_id"] as? String).map { $0 == document.id } ?? true }),
                      metadata?.projectID == nil || metadata?.projectID == document.id else { return nil }
                guard let datasetID = metadata?.datasetID ?? artifact?.datasetID ?? checkpoint?.datasetID ?? request?["dataset_id"] as? String,
                      let map = metadata?.map ?? artifact?.map ?? checkpoint?.map ?? (request?["map_kind"] as? String).flatMap(MapRole.init(rawValue:)),
                      MapRole.targets.contains(map) else { return nil }
                let progress = TrainingRunFiles.optionalJSON(folder.appendingPathComponent("progress.json"))
                let training = model?["training"] as? [String: Any]
                let settings = metadata?.settings ?? TrainingRunFiles.settings(from: request ?? training ?? savedCheckpoint?["settings"] as? [String: Any] ?? [:],
                    descriptor: model ?? savedCheckpoint)
                let localHistory = progress?["history"] as? [[String: Any]] ?? training?["history"] as? [[String: Any]] ?? savedCheckpoint?["history"] as? [[String: Any]] ?? []
                let priorHistory = progress?["prior_history"] as? [[String: Any]] ?? training?["prior_history"] as? [[String: Any]] ?? savedCheckpoint?["prior_history"] as? [[String: Any]] ?? []
                let priorEpochs = progress?["prior_epochs"] as? Int ?? training?["prior_epochs"] as? Int ?? savedCheckpoint?["prior_epochs"] as? Int ?? 0
                let priorUpdates = progress?["prior_updates"] as? Int ?? training?["prior_updates"] as? Int ?? savedCheckpoint?["prior_updates"] as? Int ?? 0
                let historyRows = priorHistory + localHistory.enumerated().map { index, row in
                    var shifted = row
                    shifted["epoch"] = (row["epoch"] as? Int ?? index + 1) + priorEpochs
                    if let update = row["update"] as? Int ?? row["updates"] as? Int { shifted["update"] = update + priorUpdates }
                    return shifted
                }
                let history = historyRows.enumerated().map { index, row in
                    TrainingMetric(epoch: row["epoch"] as? Int ?? index + 1, loss: row["loss"] as? Double,
                        validationLoss: row["validation_loss"] as? Double, learningRate: row["learning_rate"] as? Double,
                        update: row["update"] as? Int ?? row["updates"] as? Int,
                        meanGradientNorm: row["mean_gradient_norm"] as? Double, peakGradientNorm: row["peak_gradient_norm"] as? Double,
                        clippedUpdates: row["clipped_updates"] as? Int, optimizerUpdates: row["optimizer_updates"] as? Int,
                        gradientClipThreshold: row["gradient_clip_threshold"] as? Double,
                        scalarLoss: map == .normal && !TrainingRunFiles.isCompactIdentifier(settings?.modelArchitecture)
                            ? nil : (row["scalar_loss"] as? String).flatMap(NativeScalarLoss.init(rawValue:)) ?? settings?.scalarLoss)
                }
                let created = metadata?.createdAt ?? artifact?.createdAt ?? checkpoint?.modifiedAt ??
                    (try? folder.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast
                let recordedStatus = progress?["status"] as? String ?? checkpoint?.status ?? metadata?.status ?? "interrupted"
                let datasetName = artifact?.datasetName ?? model?["dataset_name"] as? String ?? savedCheckpoint?["dataset_name"] as? String ?? request?["display_name"] as? String ?? datasetID
                let defaultLabel = metadata?.label ?? request?["run_label"] as? String ?? ""
                let checkpointVersions = (try? loadCheckpointVersions(directory: folder)) ?? []
                let computed = CachedRunVersionEntry(
                    stamp: preStamp ?? [:], projectID: document.id, artifact: artifact, checkpoint: checkpoint,
                    datasetID: datasetID, datasetName: datasetName, map: map, recordedStatus: recordedStatus,
                    createdAt: created, defaultLabel: defaultLabel, settings: settings, history: history,
                    lineage: metadata?.lineage, inheritedEpochs: priorEpochs, checkpointVersions: checkpointVersions
                )
                if let preStamp, let postStamp = runDirectoryStamp(for: folder), postStamp == preStamp {
                    nextCache[folder.path] = computed
                }
                base = computed
            }
            let selected = selection.models.first { $0.datasetID == base.datasetID && $0.map == base.map }
            let active = selected?.runID ?? artifacts.first { $0.kind == "map" && $0.datasetID == base.datasetID && $0.map == base.map }?.directory.lastPathComponent
            let status = ["running", "training"].contains(base.recordedStatus) && activeTrainingControl?.runID != folder.lastPathComponent
                ? "inactive in this window" : base.recordedStatus
            let approval = artifact.map { modelApprovalState(for: $0, management: management) } ?? (approved: false, stale: false)
            let display = displayMetadata.versions.first { $0.runID == folder.lastPathComponent }
            return ModelVersion(id: folder.lastPathComponent, directory: folder, datasetID: base.datasetID,
                datasetName: base.datasetName, map: base.map, status: artifact == nil ? status : "completed",
                createdAt: base.createdAt, label: display?.name ?? base.defaultLabel, settings: base.settings,
                checkpoint: checkpoint, artifact: artifact, history: base.history, lineage: base.lineage,
                isActive: artifact != nil && active == folder.lastPathComponent,
                isApproved: approval.approved, approvalIsStale: approval.stale, notes: display?.notes ?? "",
                inheritedEpochs: base.inheritedEpochs, checkpointVersions: base.checkpointVersions)
        }.sorted { $0.createdAt > $1.createdAt }
        runVersionCache = nextCache
        return versions
    }

    func prepareTrainingStart(_ start: TrainingStart, datasetID: String, map: MapRole,
                              settings: TrainingSettings, scalarLossOverride: NativeScalarLoss? = nil) throws -> (settings: TrainingSettings, resume: TrainingResume?) {
        guard start != .fresh else {
            var fresh = settings
            let network = TrainingNetwork(rawValue: fresh.modelArchitecture)
            if fresh.isCompactArchitecture {
                guard scalarLossOverride == nil || scalarLossOverride!.isCompactObjective else {
                    throw LoomError("Compact native models require a compact training objective. Choose a residual model to use another objective.")
                }
                let defaultCompactLoss = network?.defaultObjective(for: map) ?? .linearDetailV1
                fresh.scalarLoss = scalarLossOverride ?? (settings.scalarLoss.isCompactObjective ? settings.scalarLoss : defaultCompactLoss)
            } else {
                guard scalarLossOverride == nil || map != .normal else {
                    throw LoomError("Scalar training objectives apply to depth and roughness. Normal maps retain their angular objective.")
                }
                guard !(scalarLossOverride?.isCompactObjective ?? false) else {
                    throw LoomError("Compact training objectives require a fresh compact native model.")
                }
                if map != .normal {
                    let defaultScalarLoss = network?.defaultObjective(for: map) ?? (map == .roughness ? .logitCrossEntropyV2 : .absoluteV1)
                    fresh.scalarLoss = scalarLossOverride ?? (settings.scalarLoss.isCompactObjective ? defaultScalarLoss : settings.scalarLoss)
                } else if fresh.scalarLoss.isCompactObjective {
                    fresh.scalarLoss = .absoluteV1
                }
            }
            return (fresh, nil)
        }
        let runID: String, source: TrainingWeightSource
        switch start {
        case .fresh: return (settings, nil)
        case .checkpoint(let id): runID = id; source = .checkpoint
        case .model(let id): runID = id; source = .model
        }
        let folder = try TrainingRunFiles.runDirectory(runID, projectFolder: projectFolder)
        let descriptor = try TrainingRunFiles.descriptor(at: folder, source: source)
        guard let saved = TrainingRunFiles.settings(from: (source == .checkpoint ? descriptor["settings"] : descriptor["training"]) as? [String: Any] ?? [:], descriptor: descriptor) else {
            throw LoomError("This saved version has no readable native model settings.")
        }
        if TrainingRunFiles.isCompactIdentifier(saved.modelArchitecture) {
            guard saved.scalarLoss.isCompactObjective,
                  scalarLossOverride == nil || scalarLossOverride!.isCompactObjective else {
                throw LoomError("This compact model must continue with its saved linear pixel and detail objective.")
            }
        } else {
            guard scalarLossOverride == nil || map != .normal else {
                throw LoomError("Scalar training objectives apply to depth and roughness. Normal maps retain their angular objective.")
            }
            guard !(scalarLossOverride?.isCompactObjective ?? false) else {
                throw LoomError("The linear pixel and detail objective requires a fresh compact native model.")
            }
        }
        var resolved = settings
        resolved.modelArchitecture = saved.modelArchitecture
        resolved.scalarLoss = scalarLossOverride ?? saved.scalarLoss
        resolved.modelWidth = saved.modelWidth; resolved.modelBlocks = saved.modelBlocks
        let path = source == .checkpoint ? (descriptor["weights_path"] as? String ?? "checkpoint.safetensors") : descriptor["weights_path"] as? String
        guard let path else { throw LoomError("This saved model version has no trainable weights.") }
        let weights = try TrainingRunFiles.containedFile(path, directory: folder)
        return (resolved, try TrainingRunFiles.resume(weights: weights, projectFolder: projectFolder, projectID: document.id,
            datasetID: datasetID, map: map, settings: resolved))
    }

    func loadModelSelection() throws -> ModelSelection {
        let file = projectFolder.appendingPathComponent("model-selection.json")
        guard FileManager.default.fileExists(atPath: file.path) else { return ModelSelection(projectID: document.id, models: []) }
        let selection = try JSONDecoder().decode(ModelSelection.self, from: Data(contentsOf: file))
        guard selection.schema == "loom-factory-model-selection-v1", selection.projectID == document.id,
              selection.models.allSatisfy({ MapRole.targets.contains($0.map) && TrainingRunFiles.validRunID($0.runID) }),
              Set(selection.models.map { $0.datasetID + "\u{0}" + $0.map.rawValue }).count == selection.models.count else {
            throw LoomError("The saved model selection does not belong to this source project.")
        }
        return selection
    }
}

enum TrainingRunFiles {
    static func isCompactIdentifier(_ identifier: String?) -> Bool {
        identifier.flatMap(TrainingNetwork.init(rawValue:))?.isCompact == true
    }

    private final class Cache: @unchecked Sendable {
        static let maxEntries = 512
        let lock = NSLock()
        var json: [String: (stamp: FileStamp, object: [String: Any])] = [:]
        var jsonOrder: [String] = []
        var metadata: [String: (stamp: FileStamp, value: TrainingRunMetadata)] = [:]
        var metadataOrder: [String] = []
    }
    private static let cache = Cache()

    static func clearCache() {
        cache.lock.lock()
        cache.json.removeAll()
        cache.jsonOrder.removeAll()
        cache.metadata.removeAll()
        cache.metadataOrder.removeAll()
        cache.lock.unlock()
    }

    static func cachedJSON(_ file: URL) throws -> [String: Any] {
        guard let before = FileStamp.lstat(file.path) else {
            throw LoomError("The saved model file could not be read.")
        }
        cache.lock.lock()
        let saved = cache.json[file.path]
        cache.lock.unlock()
        if let saved, saved.stamp == before {
            return saved.object
        }
        let data = try Data(contentsOf: file)
        guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw LoomError("This saved model version is incomplete or uses an unsupported format.")
        }
        if let after = FileStamp.lstat(file.path), after == before {
            cache.lock.lock()
            if cache.json[file.path] == nil {
                cache.jsonOrder.append(file.path)
            }
            cache.json[file.path] = (before, object)
            while cache.jsonOrder.count > Cache.maxEntries {
                let evicted = cache.jsonOrder.removeFirst()
                cache.json.removeValue(forKey: evicted)
            }
            cache.lock.unlock()
        }
        return object
    }

    static func metadata(at directory: URL) throws -> TrainingRunMetadata? {
        let file = directory.appendingPathComponent("run-version.json")
        guard let before = FileStamp.lstat(file.path) else { return nil }
        cache.lock.lock()
        let saved = cache.metadata[file.path]
        cache.lock.unlock()
        if let saved, saved.stamp == before, saved.value.runID == directory.lastPathComponent {
            return saved.value
        }
        let value = try JSONDecoder().decode(TrainingRunMetadata.self, from: Data(contentsOf: file))
        guard value.schema == "loom-factory-run-version-v1", value.runID == directory.lastPathComponent else {
            throw LoomError("The saved run version identity is inconsistent.")
        }
        if let after = FileStamp.lstat(file.path), after == before {
            cache.lock.lock()
            if cache.metadata[file.path] == nil {
                cache.metadataOrder.append(file.path)
            }
            cache.metadata[file.path] = (before, value)
            while cache.metadataOrder.count > Cache.maxEntries {
                let evicted = cache.metadataOrder.removeFirst()
                cache.metadata.removeValue(forKey: evicted)
            }
            cache.lock.unlock()
        }
        return value
    }

    static func writeMetadata(_ value: TrainingRunMetadata, at directory: URL) throws {
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(value).write(to: directory.appendingPathComponent("run-version.json"), options: .atomic)
    }

    static func validRunID(_ value: String) -> Bool {
        !value.isEmpty && value != "." && value != ".." && !value.contains("/") && !value.contains("\\")
    }

    static func runDirectory(_ id: String, projectFolder: URL) throws -> URL {
        guard validRunID(id) else { throw LoomError("Choose a saved run from this source project.") }
        let directory = projectFolder.appendingPathComponent("runs", isDirectory: true).appendingPathComponent(id, isDirectory: true)
        return try ownedRun(directory, projectFolder: projectFolder)
    }

    @discardableResult static func ownedRun(_ directory: URL, projectFolder: URL) throws -> URL {
        let runs = projectFolder.appendingPathComponent("runs", isDirectory: true).standardizedFileURL.resolvingSymlinksInPath()
        let canonical = directory.standardizedFileURL.resolvingSymlinksInPath()
        let properties = try directory.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        guard canonical.deletingLastPathComponent() == runs, properties.isDirectory == true, properties.isSymbolicLink != true,
              directory.standardizedFileURL.path == canonical.path else {
            throw LoomError("The saved weights must belong to an unchanged run in this source project.")
        }
        return canonical
    }

    static func containedFile(_ path: String, directory: URL) throws -> URL {
        guard !path.isEmpty, !path.hasPrefix("/"), !path.split(separator: "/").contains("..") else {
            throw LoomError("The saved model references a file outside its run.")
        }
        let file = directory.appendingPathComponent(path).standardizedFileURL
        let canonical = file.resolvingSymlinksInPath()
        let properties = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
        guard canonical.path.hasPrefix(directory.resolvingSymlinksInPath().path + "/"), file == canonical,
              properties.isRegularFile == true, properties.isSymbolicLink != true else {
            throw LoomError("A saved model file was removed or replaced by a link.")
        }
        return canonical
    }

    static func descriptor(at directory: URL, source: TrainingWeightSource, checkpointID: String? = nil) throws -> [String: Any] {
        guard source == .checkpoint || checkpointID == nil else { throw LoomError("Choose checkpoint weights to select a checkpoint revision.") }
        let name = try checkpointID.map(CheckpointArchive.filename) ?? (source == .checkpoint ? "checkpoint.json" : "model.json")
        let file = try containedFile(name, directory: directory)
        guard let value = try? cachedJSON(file),
              value["schema"] as? String == (source == .checkpoint ? "loom-factory-checkpoint-v1" : "loom-factory-model-v1"),
              source == .checkpoint || value["status"] as? String == "completed",
              checkpointID == nil || value["checkpoint_id"] as? String == checkpointID else {
            throw LoomError("This saved model version is incomplete or uses an unsupported format.")
        }
        return value
    }

    static func resume(weights: URL, projectFolder: URL, projectID: String, datasetID: String, map: MapRole,
                       settings: TrainingSettings, expectedSHA256: String? = nil, checkpointID: String? = nil) throws -> TrainingResume {
        let directory = try ownedRun(weights.deletingLastPathComponent(), projectFolder: projectFolder)
        let checkpointDescriptor = optionalJSON(directory.appendingPathComponent("checkpoint.json"))
        let checkpointPath = checkpointDescriptor?["weights_path"] as? String ?? "checkpoint.safetensors"
        let source: TrainingWeightSource = checkpointID != nil || weights.standardizedFileURL.resolvingSymlinksInPath()
            == directory.appendingPathComponent(checkpointPath).standardizedFileURL.resolvingSymlinksInPath() ? .checkpoint : .model
        let descriptor = try descriptor(at: directory, source: source, checkpointID: checkpointID)
        let architecture = try nativeArchitecture(from: descriptor, map: map)
        let nativeSettings = (source == .checkpoint ? descriptor["settings"] : descriptor["training"]) as? [String: Any] ?? [:]
        guard descriptor["project_id"] as? String == projectID, descriptor["dataset_id"] as? String == datasetID,
              descriptor["kind"] as? String == "map", descriptor["map"] as? String == map.rawValue,
              architecture.identifier == settings.modelArchitecture,
              architecture.width == settings.modelWidth, architecture.blocks == settings.modelBlocks,
              (nativeSettings["model_architecture"] as? String).map({ $0 == architecture.identifier }) ?? true else {
            throw LoomError("The saved weights do not match this project, dataset, map or native model settings.")
        }
        let declaredPath = descriptor["weights_path"] as? String ?? (source == .checkpoint ? "checkpoint.safetensors" : "")
        let file = try containedFile(declaredPath, directory: directory)
        guard file == weights.standardizedFileURL.resolvingSymlinksInPath() else { throw LoomError("The saved weights do not match their model descriptor.") }
        let hash = try sha256(file)
        if let savedHash = descriptor["weights_sha256"] as? String, savedHash != hash {
            throw LoomError("The saved weights checksum changed. Choose another model version.")
        }
        if source == .checkpoint, descriptor["weights_sha256"] as? String == nil {
            throw LoomError("This saved checkpoint has no weights checksum.")
        }
        if let expectedSHA256, expectedSHA256 != hash {
            throw LoomError("The selected weights changed before training could start.")
        }
        return TrainingResume(weights: file, sha256: hash, runID: directory.lastPathComponent, source: source)
    }

    static func validateArtifact(_ artifact: ModelArtifact, projectFolder: URL, projectID: String) throws {
        let directory = try ownedRun(artifact.directory, projectFolder: projectFolder)
        let descriptor = try descriptor(at: directory, source: .model)
        guard artifact.kind == "map", let datasetID = artifact.datasetID, let map = artifact.map,
              descriptor["project_id"] as? String == projectID, descriptor["dataset_id"] as? String == datasetID,
              descriptor["map"] as? String == map.rawValue, descriptor["architecture"] as? String == artifact.architecture,
              let weightsPath = artifact.weightsPath, descriptor["weights_path"] as? String == weightsPath,
              let coreMLPath = artifact.coreMLPath, descriptor["coreml_path"] as? String == coreMLPath else {
            throw LoomError("The completed model does not match this source project's saved version.")
        }
        _ = try nativeArchitecture(from: descriptor, map: map)
        let weights = try containedFile(weightsPath, directory: directory)
        let native = try containedFile(coreMLPath, directory: directory)
        if let hash = descriptor["weights_sha256"] as? String, hash != (try sha256(weights)) {
            throw LoomError("The completed model's weights checksum changed.")
        }
        if let hash = descriptor["coreml_sha256"] as? String, hash != (try sha256(native)) {
            throw LoomError("The completed model's native export checksum changed.")
        }
    }

    static func optionalJSON(_ url: URL) -> [String: Any]? {
        try? cachedJSON(url)
    }

    static func settings(from values: [String: Any], descriptor: [String: Any]?) -> TrainingSettings? {
        let architecture = descriptor?["architecture_config"] as? [String: Any]
        let declared = descriptor?["architecture"] as? String
        let configured = architecture?["id"] as? String
        let recorded = values["model_architecture"] as? String ?? values["modelArchitecture"] as? String
        let identity = declared ?? configured ?? recorded ?? NativeArchitecture.identifier
        guard [declared, configured, values["model_architecture"] as? String,
               values["modelArchitecture"] as? String].compactMap({ $0 }).allSatisfy({ $0 == identity }),
              TrainingNetwork(rawValue: identity) != nil,
              descriptor == nil || (declared != nil && configured != nil) else { return nil }
        let width = architecture?["width"] as? Int ?? values["width"] as? Int
            ?? values["model_width"] as? Int ?? values["modelWidth"] as? Int
        let blocks = architecture?["blocks"] as? Int ?? values["blocks"] as? Int
            ?? values["model_blocks"] as? Int ?? values["modelBlocks"] as? Int
        let size = values["image_size"] as? Int ?? descriptor?["image_size"] as? Int
        guard let width, let blocks, let size, (8...256).contains(width), (1...12).contains(blocks), (32...8192).contains(size) else { return nil }
        guard ["width", "model_width", "modelWidth"].allSatisfy({ key in
            guard let value = values[key] else { return true }
            return value as? Int == width
        }), ["blocks", "model_blocks", "modelBlocks"].allSatisfy({ key in
            guard let value = values[key] else { return true }
            return value as? Int == blocks
        }) else { return nil }
        let aliases = [
            "width": "modelWidth",
            "blocks": "modelBlocks",
            "lr_schedule": "learningRateSchedule",
            "minimum_lr_ratio": "minimumLearningRateRatio",
            "image_cache_limit_mb": "imageCacheLimitMB",
            "use_ema": "useEMA",
            "export_ema_weights": "exportEMAWeights"
        ]
        var converted: [String: Any] = [:]
        for (key, value) in values {
            let parts = key.split(separator: "_")
            let camel = parts.first.map(String.init).map { first in first + parts.dropFirst().map { $0.prefix(1).uppercased() + $0.dropFirst() }.joined() } ?? key
            converted[aliases[key] ?? camel] = value
        }
        converted["modelWidth"] = width; converted["modelBlocks"] = blocks; converted["imageSize"] = size
        converted["modelArchitecture"] = identity
        if let requestedEpochs = values["requested_epochs"] as? Int { converted["epochs"] = requestedEpochs }
        // Completed native descriptors use the backend's display name, while settings store its stable raw value.
        if converted["device"] as? String == "metal" { converted["device"] = TrainingDevice.metal.rawValue }
        guard let data = try? JSONSerialization.data(withJSONObject: converted),
              let settings = try? JSONDecoder().decode(TrainingSettings.self, from: data),
              !settings.scalarLoss.isFlowV2Objective,
              !isCompactIdentifier(identity)
                || (blocks == 1 && size % 8 == 0 && settings.scalarLoss.isCompactObjective) else { return nil }
        return settings
    }

    /// Resolve only registered immutable architectures, checking the outer
    /// identity against its constructor settings before any saved model loads.
    static func nativeArchitecture(from descriptor: [String: Any], map: MapRole) throws -> NativeArchitecture {
        guard MapRole.targets.contains(map), let identity = descriptor["architecture"] as? String,
              let configuration = descriptor["architecture_config"] as? [String: Any],
              configuration["id"] as? String == identity,
              let width = configuration["width"] as? Int, let blocks = configuration["blocks"] as? Int else {
            throw LoomError("The saved model has an inconsistent native architecture identity.")
        }
        let architecture = try NativeArchitecture(mapKind: map.rawValue, width: width, blocks: blocks, identifier: identity)
        guard (configuration["input_channels"] as? Int).map({ $0 == 3 }) ?? true,
              (configuration["output_channels"] as? Int).map({ $0 == architecture.outputChannels }) ?? true else {
            throw LoomError("The saved model's channels do not match its material map.")
        }
        if architecture.isPyramid {
            guard configuration["scale_channels"] as? [Int] == [width, width * 2, width * 4],
                  configuration["residual_scale"] as? Int == 4,
                  configuration["upsampling"] as? String == "nearest-2x-trim-to-skip" else {
                throw LoomError("The saved pyramid model's feature scales are inconsistent.")
            }
        } else if architecture.isCompact {
            let expected = architecture.descriptor
            var requiredKeys = ["input", "output", "input_channels", "output_channels", "normal_convention",
                        "head_activation", "padding", "scale_channels", "blocks_per_stage", "stage_count",
                        "upsampling", "grid_multiple", "minimum_grid_size", "normal_output_transform", "lora_scope"]
            if architecture.isCompactV2 {
                requiredKeys.append(contentsOf: [
                    "stage_blocks", "middle_blocks", "middle_dilations",
                    "local_attention_kernels", "stem_skip", "context_halo"
                ])
            }
            for key in requiredKeys {
                guard let actual = configuration[key], let value = expected[key],
                      NSDictionary(dictionary: [key: actual]).isEqual(to: [key: value]) else {
                    throw LoomError("The saved compact model's \(key) contract is inconsistent.")
                }
            }
        }
        if architecture.usesLeakyActivation {
            guard configuration["hidden_activation"] as? String == "leaky-relu",
                  configuration["negative_slope"] as? Double == 0.1 else {
                throw LoomError("The saved model's versioned hidden activation is inconsistent.")
            }
        }
        if architecture.isPyramidV2 {
            guard configuration["head_activation"] as? String == architecture.descriptor["head_activation"] as? String else {
                throw LoomError("The saved Pyramid v2 model's output head is inconsistent.")
            }
        }
        return architecture
    }

    static func sha256(_ file: URL) throws -> String {
        try NativeFileHash.sha256(file)
    }
}
